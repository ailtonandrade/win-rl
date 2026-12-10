"""Walk-forward dos 5 meteorologistas: cada um olha uma coisa diferente e a decisao e por votacao.

  Curto    : o desenho da ultima hora (o analogo de sempre)
  Longo    : o desenho das ultimas 3 horas
  Contexto : a ultima hora mais dolar e juros
  Rapido   : preve so os proximos 30 minutos
  Multidao : consulta 150 analogos em vez de 50 (opiniao mais "media")

Cada um vota compra, venda ou nada (vantagem sobe-desce acima do limiar). O time entra quando
VOTOS_PARA_ENTRAR concordam; a operacao e a mesma do analogo sozinho (barreira x ATR, sai em 1 hora).
Mesmas janelas e mesma regra de escolha do analogos_wf.py: nada do teste nem do futuro decide nada.
Compara: cada meteorologista sozinho, a votacao e a media das previsoes; e mede quanto eles concordam
(votacao so ajuda se eles erram em momentos diferentes).

Formatos de time em que o Curto e o capitao (so ele propoe entrada) e os outros 4 opinam no mesmo limiar:
  VETO     : nao entra se OPOSICAO_VETO ou mais colegas apostam no lado contrario
  CONFIRMA : so entra se pelo menos 1 colega aposta no mesmo lado
  TAMANHO  : entradas do Curto, com 1 contrato + 1 por colega que concorda (no maximo 3)

  python scripts/meteorologistas_wf.py [--threads N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from winrl import backtest  # noqa: E402
from winrl.analogos import AnalogConfig, AnalogTrader, Scaler, atr, forecast, neighbours, outcomes, state  # noqa: E402
from winrl.data import load  # noqa: E402
from winrl.team import load_settings  # noqa: E402

BARREIRAS = [1.0, 1.5, 2.0, 3.0]
LIMIARES = [.05, .10, .15, .20, .25, .30]
MIN_TRADES_DIA = 0.5
JANELA, SELECAO, BIBLIOTECA_MIN = 60, 120, 240
VOTOS_PARA_ENTRAR = 3
OPOSICAO_VETO = 2
MAX_CONTRATOS = 3
H = AnalogConfig.horizonte

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=0)
args = ap.parse_args()
if args.threads:
    torch.set_num_threads(args.threads)

t0 = time.time()
s = load_settings(ROOT / "megazord.ini")
df = load(s.simbolo, s.timeframe, context=True).sort_values("time").reset_index(drop=True)
ctx_cols = [c for c in df if c.startswith(("wdo_", "di_"))]
plain = df.drop(columns=ctx_cols)
TIME = [  # nome, config, dados que ele enxerga
    ("Curto", AnalogConfig(), plain),
    ("Longo", AnalogConfig(janela=36), plain),
    ("Contexto", AnalogConfig(), df),
    ("Rapido", AnalogConfig(horizonte=6), plain),
    ("Multidao", AnalogConfig(vizinhos=150), plain),
]
NOMES = [n for n, _, _ in TIME]
vol = atr(df).to_numpy()
X = {n: state(d, c) for n, c, d in TIME}
labels = {n: {B: outcomes(df, B * vol, c.horizonte) for B in BARREIRAS} for n, c, _ in TIME}
trade_labels = labels["Curto"]
entry = trade_labels[BARREIRAS[0]] >= 0
days = np.array(sorted(df["time"].dt.date.unique()))
dday = df["time"].dt.date.to_numpy()
times = df["time"].to_numpy()
print(f"{len(df):,} candles, contexto em {len(ctx_cols)} colunas; estados: "
      + ", ".join(f"{n} {X[n].shape[1]}" for n in NOMES), flush=True)


def mask(ds):
    return np.isin(dday, ds)


def predict(lib_days, query_days):
    """Previsoes de cada meteorologista para cada barreira, nas mesmas linhas q."""
    lib = mask(lib_days) & entry
    q = np.flatnonzero(mask(query_days) & entry)
    rows = np.flatnonzero(lib)
    out = {}
    for n, c, _ in TIME:
        sc = Scaler(X[n][lib], c)
        idx, dist = neighbours(sc(X[n][lib]), sc(X[n].iloc[q]), c.vizinhos)
        out[n] = {}
        for B in BARREIRAS:
            y = labels[n][B][rows]
            y = np.where(y < 0, 2, y)  # o rapido pode nao ter entrada onde o curto tem: conta como lateral
            clim = np.bincount(y, minlength=3) / len(y)
            out[n][B] = forecast(y, idx, dist, clim, c)
    return q, out


def run(q, p, B, thr, ds):
    probs = {times[r]: (p[k], round(B * vol[r] / 5) * 5) for k, r in enumerate(q)}
    return backtest.run(df[mask(ds)], AnalogTrader(probs, thr, H))


def votacao(preds, B, thr):
    """Probabilidade sintetica: 100% no lado com VOTOS_PARA_ENTRAR votos, senao lateral (limiar .5 no trader)."""
    e = np.stack([preds[n][B][:, 0] - preds[n][B][:, 1] for n in NOMES])
    v = np.where(e >= thr, 1, np.where(e <= -thr, -1, 0))
    up, dn = (v > 0).sum(0) >= VOTOS_PARA_ENTRAR, (v < 0).sum(0) >= VOTOS_PARA_ENTRAR
    p = np.zeros((e.shape[1], 3))
    p[up, 0], p[dn, 1], p[~(up | dn), 2] = 1, 1, 1
    return p


def media(preds, B):
    return np.mean([preds[n][B] for n in NOMES], axis=0)


def apoio(preds, B, thr):
    """Por linha: quantos colegas apostam no lado do capitao e quantos no lado contrario."""
    e = np.stack([preds[n][B][:, 0] - preds[n][B][:, 1] for n in NOMES])
    v = np.where(e >= thr, 1, np.where(e <= -thr, -1, 0))
    lider, outros = v[0], v[1:]
    return lider, (outros == lider).sum(0) * (lider != 0), (outros == -lider).sum(0) * (lider != 0)


def capitao(preds, B, thr, modo):
    lider, a_favor, contra = apoio(preds, B, thr)
    barra = (lider != 0) & ((contra >= OPOSICAO_VETO) if modo == "VETO" else (a_favor < 1))
    p = preds[NOMES[0]][B].copy()
    p[barra] = (0, 0, 1)
    return p


def contratos(f, q, preds, B, thr):
    """TAMANHO: o candle de entrada e o seguinte ao sinal, no mesmo dia."""
    _, a_favor, _ = apoio(preds, B, thr)
    n = {}
    for k, r in enumerate(q):
        if r + 1 < len(times) and dday[r + 1] == dday[r]:
            n[pd.Timestamp(times[r + 1])] = 1 + min(MAX_CONTRATOS - 1, int(a_favor[k]))
    f = f.copy()
    f["contratos"] = [n.get(pd.Timestamp(t), 1) for t in f["entry_time"]] if len(f) else []
    f["pts"] = f["pts"] * f["contratos"] if len(f) else f["pts"]
    return f


TIMES = ["VETO", "CONFIRMA", "TAMANHO"]
ESTRATEGIAS = NOMES + ["VOTACAO", "MEDIA"] + TIMES


def candidatos(preds, est):
    """(barreira, limiar, probabilidades, limiar do trader) de cada combinacao da estrategia."""
    for B in BARREIRAS:
        for thr in LIMIARES:
            if est == "VOTACAO":
                yield B, thr, votacao(preds, B, thr), .5
            elif est == "MEDIA":
                yield B, thr, media(preds, B), thr
            elif est in ("VETO", "CONFIRMA"):
                yield B, thr, capitao(preds, B, thr, est), thr
            else:
                yield B, thr, preds[est][B], thr


starts = list(range(BIBLIOTECA_MIN + SELECAO, len(days) - JANELA // 2, JANELA))
print(f"{len(days)} pregoes, {len(starts)} janelas de {JANELA}; selecao nos {SELECAO} anteriores; "
      f"entra com {VOTOS_PARA_ENTRAR} de {len(NOMES)} votos", flush=True)
frames = {e: [] for e in ESTRATEGIAS}
rows, concordancia = [], []
for k, st in enumerate(starts):
    test, sel = days[st:st + JANELA], days[st - SELECAO:st]
    q, preds = predict(days[:st - SELECAO], sel)
    escolha = {}
    for est in ESTRATEGIAS:
        if est == "TAMANHO":  # mesmas entradas do capitao; o time so mexe no tamanho
            escolha[est] = escolha[NOMES[0]]
            continue
        best = None
        for B, thr, p, tthr in candidatos(preds, est):
            sm = run(q, p, B, tthr, sel).summary()
            if sm["trades"] and sm["trades/dia"] >= MIN_TRADES_DIA and (best is None or sm["total pts"] > best[2]):
                best = (B, thr, sm["total pts"])
        escolha[est] = best[:2] if best else (2.0, .20)
    q, preds = predict(days[:st], test)
    # concordancia: correlacao das vantagens (sobe - desce) entre os meteorologistas, na barreira de 2 ATR
    e = np.stack([preds[n][2.0][:, 0] - preds[n][2.0][:, 1] for n in NOMES])
    concordancia.append(np.corrcoef(e))
    row = {"janela": k + 1, "de": str(test[0]), "ate": str(test[-1])}
    for est in ESTRATEGIAS:
        B, thr = escolha[est]
        p = (votacao(preds, B, thr) if est == "VOTACAO" else media(preds, B) if est == "MEDIA"
             else capitao(preds, B, thr, est) if est in ("VETO", "CONFIRMA")
             else preds[NOMES[0]][B] if est == "TAMANHO" else preds[est][B])
        f = run(q, p, B, .5 if est == "VOTACAO" else thr, test).frame()
        if est == "TAMANHO":
            f = contratos(f, q, preds, B, thr)
        frames[est].append(f)
        row[est] = {"escolha": f"{B}/{thr:.2f}", "trades": len(f), "pts": round(f["pts"].sum()) if len(f) else 0}
    rows.append(row)
    print(f"  janela {k + 1} {row['de']} a {row['ate']}: "
          + " | ".join(f"{est} {row[est]['pts']:+,} ({row[est]['trades']})" for est in ESTRATEGIAS), flush=True)


def total(fs, label):
    f = pd.concat([x for x in fs if len(x)], ignore_index=True)
    n = f.pop("contratos") if "contratos" in f else pd.Series(1, index=f.index)
    sm = backtest.Result([backtest.Trade(**r) for r in f.to_dict("records")]).summary(label)
    sm["acerto"] = round(float((f["pts"] > 0).mean()), 4)
    dia = f.groupby("day")["pts"].sum()
    sm["pior dia"] = round(float(dia.min()))
    sm["dias negativos"] = f"{(dia < 0).mean():.0%}"
    sm["contratos medios"] = round(float(n.mean()), 2)
    sm["pts por contrato"] = round(float(f["pts"].sum() / n.sum()))
    return sm


res = {}
print("\nRESUMO (todas as janelas juntas, fora da amostra)")
for est in ESTRATEGIAS:
    sm = total(frames[est], est)
    sm["janelas_positivas"] = int(sum(r[est]["pts"] > 0 for r in rows))
    res[est] = sm
    print(f"  {est:9s} {sm['total pts']:+9,.0f} pts  {sm['trades']:5d} neg  acerto {sm['acerto']:.1%}  "
          f"janelas + {sm['janelas_positivas']}/{len(rows)}  max DD {sm['max DD pts']:,}  pior dia {sm['pior dia']:+,}  "
          f"dias - {sm['dias negativos']}  contratos {sm['contratos medios']}", flush=True)
C = np.mean(concordancia, axis=0)
print("\nCONCORDANCIA (correlacao media das opinioes; 1 = pensam igual, 0 = independentes)")
print("           " + " ".join(f"{n[:8]:>8s}" for n in NOMES))
for i, n in enumerate(NOMES):
    print(f"  {n:9s}" + " ".join(f"{C[i, j]:8.2f}" for j in range(len(NOMES))))
out = ROOT / "reports"
out.mkdir(exist_ok=True)
(out / "meteorologistas_wf.json").write_text(json.dumps({
    "gerado": time.strftime("%Y-%m-%d %H:%M"), "votos_para_entrar": VOTOS_PARA_ENTRAR,
    "oposicao_veto": OPOSICAO_VETO, "max_contratos": MAX_CONTRATOS, "janelas": rows, "resumo": res,
    "concordancia": {n: {m: round(float(C[i, j]), 3) for j, m in enumerate(NOMES)} for i, n in enumerate(NOMES)}},
    ensure_ascii=False, indent=1, default=str))
print(f"\nrelatorio em reports/meteorologistas_wf.json  ({time.time() - t0:.0f}s)")
