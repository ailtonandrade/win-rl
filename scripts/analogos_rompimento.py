"""Hipotese: "quando o mapa preve movimento, o movimento segue o lado em que ja comecou".

Definida ANTES do teste, sem nenhum parametro escolhido pelos dados:
  - mapa preve movimento: chance de lateral pelo menos 10 pontos percentuais ABAIXO do normal
    (climatologia da biblioteca), com barreira de 2 x ATR e janela de 1 hora;
  - lado: o sentido dos ultimos 15 minutos (fechamento agora contra o de 3 candles atras);
  - operacao: entra nesse lado na abertura seguinte, stop e alvo de 2 x ATR, sai em 1 hora, zera no fim do dia.
Controle: o MESMO gatilho de lado (ultimos 15 minutos) sem o filtro do mapa. Se o filtro nao melhorar
o controle, o mapa nao ajuda a achar a direcao.

Walk-forward nas mesmas 9 janelas de 60 pregoes; biblioteca = tudo antes de cada janela.

  python scripts/analogos_rompimento.py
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
from winrl.analogos import AnalogConfig, Scaler, atr, forecast, neighbours, outcomes, state  # noqa: E402
from winrl.data import load  # noqa: E402
from winrl.team import load_settings  # noqa: E402

B, DELTA, LOOKBACK = 2.0, .10, 3
JANELA, BIBLIOTECA_MIN = 60, 360  # mesmas janelas do analogos_wf.py (240 + 120 de selecao, aqui sem selecao)


class Rompimento:
    """Entra no sentido dos ultimos 15 min; com mapa=True so quando o mapa preve movimento."""

    def __init__(self, sig: dict, horizon: int, usar_mapa: bool):
        self.sig, self.h, self.mapa = sig, horizon, usar_mapa

    def reset(self, day):
        self.held = 0

    def __call__(self, d, i, pos):
        from winrl.backtest import Order
        if pos != 0:
            self.held += 1
            return Order(0) if self.held >= self.h else None
        self.held = 0
        got = self.sig.get(d["time"].iloc[i])
        if got is None:
            return None
        lado, mexe, b = got
        if lado == 0 or (self.mapa and not mexe):
            return None
        return Order(lado, sl_pts=b, tp_pts=b)


t0 = time.time()
s = load_settings(ROOT / "megazord.ini")
cfg = AnalogConfig()
df = load(s.simbolo, s.timeframe).sort_values("time").reset_index(drop=True)
X = state(df, cfg)
vol = atr(df).to_numpy()
y_all = outcomes(df, B * vol, cfg.horizonte)
entry = y_all >= 0
c = df["close"].to_numpy()
dday = df["time"].dt.date.to_numpy()
same_day = np.r_[np.zeros(LOOKBACK, bool), dday[LOOKBACK:] == dday[:-LOOKBACK]]
lado_all = np.where(same_day, np.sign(c - np.r_[np.full(LOOKBACK, np.nan), c[:-LOOKBACK]]), 0).astype(int)
days = np.array(sorted(set(dday)))
times = df["time"].to_numpy()

rows, frames = [], {"mapa": [], "controle": []}
starts = list(range(BIBLIOTECA_MIN, len(days) - JANELA // 2, JANELA))
print(f"hipotese fixa: lateral <= normal - {DELTA:.0%}, lado = ultimos {LOOKBACK * 5} min, barreira {B} x ATR", flush=True)
for k, st in enumerate(starts):
    test = days[st:st + JANELA]
    lib = np.isin(dday, days[:st]) & entry
    q = np.flatnonzero(np.isin(dday, test) & entry)
    sc = Scaler(X[lib], cfg)
    idx, dist = neighbours(sc(X[lib]), sc(X.iloc[q]), cfg.vizinhos)
    y_lib = y_all[lib]
    clim = np.bincount(y_lib, minlength=3) / len(y_lib)
    p = forecast(y_lib, idx, dist, clim, cfg)
    mexe = p[:, 2] <= clim[2] - DELTA
    sig = {times[r]: (lado_all[r], bool(mexe[j]), round(B * vol[r] / 5) * 5) for j, r in enumerate(q)}
    mask = np.isin(dday, test)
    res = {}
    for nome, usar in (("mapa", True), ("controle", False)):
        f = backtest.run(df[mask], Rompimento(sig, cfg.horizonte, usar)).frame()
        frames[nome].append(f)
        res[nome] = (len(f), round(f["pts"].sum()) if len(f) else 0)
    # direcao pura: quando o mapa preve movimento e o preco anda 2 ATR, foi para o lado dos ultimos 15 min?
    yq, lq = y_all[q], lado_all[q]
    sel = mexe & (yq < 2) & (lq != 0)
    acerto = float(((yq[sel] == 0) == (lq[sel] > 0)).mean()) if sel.any() else float("nan")
    sel_c = (yq < 2) & (lq != 0)
    acerto_c = float(((yq[sel_c] == 0) == (lq[sel_c] > 0)).mean()) if sel_c.any() else float("nan")
    rows.append({"janela": k + 1, "de": str(test[0]), "ate": str(test[-1]), "mapa_neg": res["mapa"][0], "mapa_pts": res["mapa"][1],
                 "controle_neg": res["controle"][0], "controle_pts": res["controle"][1],
                 "acerto_lado_mapa": acerto, "acerto_lado_controle": acerto_c, "casos_mapa": int(sel.sum())})
    r = rows[-1]
    print(f"  janela {k + 1} {r['de']} a {r['ate']}: com mapa {r['mapa_pts']:+7,} pts ({r['mapa_neg']} neg) | "
          f"controle {r['controle_pts']:+7,} pts ({r['controle_neg']} neg) | lado certo {acerto:.1%} com mapa "
          f"({r['casos_mapa']:,} casos) x {acerto_c:.1%} sem", flush=True)


def total(fs, label):
    f = pd.concat([x for x in fs if len(x)], ignore_index=True)
    return backtest.Result([backtest.Trade(**r) for r in f.to_dict("records")]).summary(label)


tab = pd.DataFrame(rows)
sm, sc_ = total(frames["mapa"], "COM MAPA"), total(frames["controle"], "CONTROLE")
print("\nRESUMO")
print(f"  com mapa: {json.dumps(sm, ensure_ascii=False)}  | janelas positivas {(tab['mapa_pts'] > 0).sum()} de {len(tab)}")
print(f"  controle: {json.dumps(sc_, ensure_ascii=False)}  | janelas positivas {(tab['controle_pts'] > 0).sum()} de {len(tab)}")
w = tab["casos_mapa"]
print(f"  lado certo quando o mapa preve movimento: {np.average(tab['acerto_lado_mapa'], weights=w):.1%} "
      f"(sem mapa: {tab['acerto_lado_controle'].mean():.1%}; 50% = cara ou coroa)")
out = ROOT / "reports"
out.mkdir(exist_ok=True)
(out / "analogos_rompimento.json").write_text(json.dumps({"gerado": time.strftime("%Y-%m-%d %H:%M"), "janelas": rows,
                                                          "com_mapa": sm, "controle": sc_}, ensure_ascii=False, indent=1))
print(f"\nrelatorio em reports/analogos_rompimento.json  ({time.time() - t0:.0f}s)")
