"""Walk-forward dos analogos: o metodo inteiro refeito em janelas que andam no tempo.

Em cada janela de TESTE (JANELA pregoes seguidos):
  - a escolha de barreira e limiar e feita nos SELECAO pregoes logo antes, com analogos so do passado deles;
  - a previsao do teste usa como biblioteca tudo antes da janela.
Nada da janela, nem do futuro dela, entra em nenhuma decisao. Se o resultado for real, ele aparece
na maioria das janelas; se foi sorte da combinacao escolhida, some.

Tambem roda a regra fixa do relatorio (2.0 x ATR, limiar 0.20) em cada janela, marcando as janelas
que ja tinham sido usadas para escolhe-la (dentro da amostra).

  python scripts/analogos_wf.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from winrl import backtest  # noqa: E402
from winrl.analogos import (AnalogConfig, AnalogTrader, Scaler, atr, brier, forecast,  # noqa: E402
                            neighbours, outcomes, state)
from winrl.data import load  # noqa: E402
from winrl.team import load_settings  # noqa: E402

BARREIRAS = [1.0, 1.5, 2.0, 3.0]
LIMIARES = [.05, .10, .15, .20, .25, .30]
FIXA = (2.0, .20)
MIN_TRADES_DIA = 0.5
JANELA, SELECAO, BIBLIOTECA_MIN = 60, 120, 240

import argparse  # noqa: E402

import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vizinhos", type=int, default=AnalogConfig.vizinhos)
ap.add_argument("--contexto", action="store_true", help="dolar e juros no estado")
ap.add_argument("--tag", default="", help="sufixo do relatorio, para comparar variantes")
ap.add_argument("--threads", type=int, default=0)
args = ap.parse_args()
if args.threads:
    torch.set_num_threads(args.threads)

t0 = time.time()
s = load_settings(ROOT / "megazord.ini")
cfg = AnalogConfig(vizinhos=args.vizinhos)
df = load(s.simbolo, s.timeframe, context=args.contexto).sort_values("time").reset_index(drop=True)
print(f"variante: vizinhos {cfg.vizinhos}, contexto {'dolar+juros' if args.contexto else 'nao'}", flush=True)
X = state(df, cfg)
vol = atr(df).to_numpy()
labels = {B: outcomes(df, B * vol, cfg.horizonte) for B in BARREIRAS}
entry = labels[BARREIRAS[0]] >= 0
days = np.array(sorted(df["time"].dt.date.unique()))
dday = df["time"].dt.date.to_numpy()
times = df["time"].to_numpy()
in_sample_fixa = set(days[int(len(days) * .6):int(len(days) * (.6 + s.validacao_frac))])  # onde a regra fixa foi escolhida


def mask(ds):
    return np.isin(dday, ds)


def predict(lib_days, query_days):
    lib = mask(lib_days) & entry
    q = np.flatnonzero(mask(query_days) & entry)
    sc = Scaler(X[lib], cfg)
    idx, dist = neighbours(sc(X[lib]), sc(X.iloc[q]), cfg.vizinhos)
    rows = np.flatnonzero(lib)
    out = {}
    for B in BARREIRAS:
        y = labels[B][rows]
        clim = np.bincount(y, minlength=3) / len(y)
        out[B] = (forecast(y, idx, dist, clim, cfg), clim)
    return q, out


def trade(q, p, B, thr, ds):
    probs = {times[r]: (p[k], round(B * vol[r] / 5) * 5) for k, r in enumerate(q)}
    return backtest.run(df[mask(ds)], AnalogTrader(probs, thr, cfg.horizonte))


starts = list(range(BIBLIOTECA_MIN + SELECAO, len(days) - JANELA // 2, JANELA))
print(f"{len(days)} pregoes, {len(starts)} janelas de {JANELA} pregoes; selecao nos {SELECAO} anteriores", flush=True)
rows, all_wf, all_fix = [], [], []
for k, st in enumerate(starts):
    test = days[st:st + JANELA]
    sel = days[st - SELECAO:st]
    # 1) escolha na selecao, so com o passado dela
    q, preds = predict(days[:st - SELECAO], sel)
    best = None
    for B in BARREIRAS:
        for thr in LIMIARES:
            sm = trade(q, preds[B][0], B, thr, sel).summary()
            if sm["trades"] and sm["trades/dia"] >= MIN_TRADES_DIA and (best is None or sm["total pts"] > best[2]):
                best = (B, thr, sm["total pts"])
    # 2) teste com tudo antes da janela
    q, preds = predict(days[:st], test)
    B, thr = (best[0], best[1]) if best else FIXA
    wf = trade(q, preds[B][0], B, thr, test)
    fx = trade(q, preds[FIXA[0]][0], *FIXA, test)
    yq = labels[FIXA[0]][q]
    p, clim = preds[FIXA[0]]
    skill = 1 - brier(p, yq) / brier(np.tile(clim, (len(yq), 1)), yq)
    wf_f, fx_f = wf.frame(), fx.frame()
    all_wf.append(wf_f)
    all_fix.append(fx_f)
    row = {"janela": k + 1, "de": str(test[0]), "ate": str(test[-1]), "escolha": f"{B} ATR / {thr:.2f}",
           "wf_trades": len(wf_f), "wf_pts": round(wf_f["pts"].sum()) if len(wf_f) else 0,
           "fixa_trades": len(fx_f), "fixa_pts": round(fx_f["pts"].sum()) if len(fx_f) else 0,
           "fixa_dentro_amostra": bool(set(test) & in_sample_fixa), "skill_clima": round(skill, 4)}
    rows.append(row)
    print(f"  janela {k + 1:2d} {row['de']} a {row['ate']}: escolheu {row['escolha']:>12} -> {row['wf_pts']:+7,} pts "
          f"({row['wf_trades']} neg) | regra fixa {row['fixa_pts']:+7,} pts{' (dentro da amostra)' if row['fixa_dentro_amostra'] else ''}"
          f" | skill {skill:+.1%}", flush=True)


def total(frames, label):
    f = pd.concat([x for x in frames if len(x)], ignore_index=True)
    return backtest.Result([backtest.Trade(**r) for r in f.to_dict("records")]).summary(label), f


tab = pd.DataFrame(rows)
wf_sum, wf_all = total(all_wf, "WALK-FORWARD")
fx_sum, _ = total(all_fix, "REGRA FIXA")
fx_out = tab[~tab["fixa_dentro_amostra"]]
print("\nRESUMO")
print(f"  walk-forward (metodo inteiro refeito a cada janela): {json.dumps(wf_sum, ensure_ascii=False)}")
print(f"    janelas positivas: {(tab['wf_pts'] > 0).sum()} de {len(tab)}")
print(f"  regra fixa 2.0 ATR / 0.20 em todas as janelas: {json.dumps(fx_sum, ensure_ascii=False)}")
print(f"    fora da amostra: {(fx_out['fixa_pts'] > 0).sum()} de {len(fx_out)} janelas positivas, {fx_out['fixa_pts'].sum():+,} pts")
print(f"  skill de previsao contra climatologia: media {tab['skill_clima'].mean():+.2%}, positiva em {(tab['skill_clima'] > 0).sum()} de {len(tab)} janelas")
out = ROOT / "reports"
out.mkdir(exist_ok=True)
(out / f"analogos_wf{args.tag}.json").write_text(json.dumps({"gerado": time.strftime("%Y-%m-%d %H:%M"), "janelas": rows,
                                                   "walk_forward": wf_sum, "regra_fixa": fx_sum}, ensure_ascii=False, indent=1))
print(f"\nrelatorio em reports/analogos_wf{args.tag}.json  ({time.time() - t0:.0f}s)")
