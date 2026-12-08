"""Previsao do tempo do WIN: metodo dos analogos, julgado com a regua da meteorologia.

1. escolhe a barreira (B) e o limiar de entrada na VALIDACAO, com a biblioteca de analogos = estudo;
2. no TESTE (os mesmos ultimos pregoes da prova do Emillion), biblioteca = estudo + validacao:
   - Brier das previsoes contra a climatologia e a climatologia por horario (skill > 0 = previsao vale algo);
   - calibracao: quando diz X% de sobe, acontece quanto?
   - operando: resultado com custos, no mesmo formato da prova do Emillion.

  python scripts/analogos.py            (usa megazord.ini para simbolo, tempo grafico e dias de teste)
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
                            neighbours, outcomes, reliability, state)
from winrl.data import load  # noqa: E402
from winrl.team import load_settings  # noqa: E402

BARREIRAS = [1.0, 1.5, 2.0, 3.0]  # multiplos do ATR do candle: a mesma "distancia" em qualquer epoca
LIMIARES = [.05, .10, .15, .20, .25, .30]
MIN_TRADES_DIA = 0.5

t0 = time.time()
s = load_settings(ROOT / "megazord.ini")
cfg = AnalogConfig()
df = load(s.simbolo, s.timeframe).sort_values("time").reset_index(drop=True)
X = state(df, cfg)
days = np.array(sorted(df["time"].dt.date.unique()))
a, b = int(len(days) * .6), int(len(days) * (.6 + s.validacao_frac))
test_days = days[b:][-s.dias_teste_painel:]
dday = df["time"].dt.date.to_numpy()
is_train, is_val, is_test = np.isin(dday, days[:a]), np.isin(dday, days[a:b]), np.isin(dday, test_days)
vol = atr(df).to_numpy()
labels = {B: outcomes(df, B * vol, cfg.horizonte) for B in BARREIRAS}
print(f"{len(days)} pregoes: estudo {a}, validacao {b - a}, teste {len(test_days)} "
      f"({test_days[0]} a {test_days[-1]})", flush=True)


def run_block(lib_mask, query_mask):
    """Analogos de cada candle consultado (com entrada possivel) na biblioteca do passado."""
    lib_mask = lib_mask & (labels[BARREIRAS[0]] >= 0)  # so candles com desfecho viram analogos
    scaler = Scaler(X[lib_mask], cfg)
    q =np.flatnonzero(query_mask & (labels[BARREIRAS[0]] >= 0))
    idx, dist = neighbours(scaler(X[lib_mask]), scaler(X.iloc[q]), cfg.vizinhos)
    return np.flatnonzero(lib_mask), q, idx, dist


def probs_for(B, lib_rows, q, idx, dist):
    y_lib = labels[B][lib_rows]
    clim = np.bincount(y_lib, minlength=3) / len(y_lib)
    return forecast(y_lib, idx, dist, clim, cfg), clim


def trade(B, thr, q, p, mask):
    probs = {df["time"].iat[r]: (p[k], round(B * vol[r] / 5) * 5) for k, r in enumerate(q)}
    return backtest.run(df[mask], AnalogTrader(probs, thr, cfg.horizonte))


# ------------------------------------------------------------------ escolha na validacao
lib_rows, q, idx, dist = run_block(is_train, is_val)
grid = []
for B in BARREIRAS:
    p, clim = probs_for(B, lib_rows, q, idx, dist)
    y = labels[B][q]
    for thr in LIMIARES:
        sm = trade(B, thr, q, p, is_val).summary(f"B{B} L{thr:.2f}")
        grid.append({"barreira": B, "limiar": thr, "brier": round(brier(p, y), 4),
                     "brier_clima": round(brier(np.tile(clim, (len(y), 1)), y), 4), **sm})
val_tab = pd.DataFrame(grid)
print("\nVALIDACAO (escolha da barreira e do limiar)")
print(val_tab[["barreira", "limiar", "brier", "brier_clima", "trades", "trades/dia", "acerto", "pts/trade", "total pts", "max DD pts"]]
      .to_string(index=False), flush=True)
ok = val_tab[val_tab["trades/dia"].fillna(0) >= MIN_TRADES_DIA]
best = ok.loc[ok["total pts"].idxmax()] if len(ok) else val_tab.loc[val_tab["total pts"].fillna(-1e9).idxmax()]
B, thr = float(best["barreira"]), float(best["limiar"])
print(f"\nescolhido na validacao: barreira {B} x ATR (~{B * np.median(vol[is_test]):.0f} pts no teste), limiar {thr:.2f}", flush=True)

# ------------------------------------------------------------------ teste: regua da meteorologia
lib_rows, q, idx, dist = run_block(is_train | is_val, is_test)
p, clim = probs_for(B, lib_rows, q, idx, dist)
y = labels[B][q]
y_lib = labels[B][lib_rows]
hours = X["hora"].to_numpy()
hb_lib, hb_q = np.floor(hours[lib_rows] * 2), np.floor(hours[q] * 2)  # meia hora
per_hour = {h: np.bincount(y_lib[(hb_lib == h) & (y_lib >= 0)], minlength=3) for h in np.unique(hb_q)}
clim_hour = np.array([per_hour[h] for h in hb_q], float)
clim_hour = (clim_hour + 10 * clim) / (clim_hour.sum(1, keepdims=True) + 10)
bs, bs_c, bs_h = brier(p, y), brier(np.tile(clim, (len(y), 1)), y), brier(clim_hour, y)
skill, skill_h = 1 - bs / bs_c, 1 - bs / bs_h
rel = reliability(p[:, 0], (y == 0).astype(float))
# direcao: so nos casos em que alguma barreira foi tocada, a previsao acerta o LADO melhor que cara ou coroa?
moved = y < 2
up_share = p[moved, 0] / (p[moved, 0] + p[moved, 1])
hit_up = (y[moved] == 0).astype(float)
base_up = float(np.mean(labels[B][lib_rows][labels[B][lib_rows] < 2] == 0))
bs_dir, bs_dir_c = float(((up_share - hit_up) ** 2).mean()), float(((base_up - hit_up) ** 2).mean())
skill_dir = 1 - bs_dir / bs_dir_c
strong = np.abs(p[moved, 0] - p[moved, 1]) >= thr
dir_hit = float(((up_share[strong] > .5) == (hit_up[strong] == 1)).mean()) if strong.any() else float("nan")
res = trade(B, thr, q, p, is_test)
sm = res.summary("ANALOGOS")
frame = res.frame()
by_day = frame.groupby("day")["pts"].sum() if len(frame) else pd.Series(dtype=float)

print(f"\nTESTE ({len(test_days)} pregoes, {len(q):,} previsoes)")
print(f"  frequencias reais: sobe {np.mean(y == 0):.1%}  desce {np.mean(y == 1):.1%}  lateral {np.mean(y == 2):.1%}")
print(f"  Brier analogos {bs:.4f} | climatologia {bs_c:.4f} | climatologia por horario {bs_h:.4f}")
print(f"  skill contra climatologia: {skill:+.2%}   contra climatologia por horario: {skill_h:+.2%}")
print("  calibracao (chance de SOBE):")
for r in rel:
    print(f"    previsto {r['faixa']:>8}: {r['casos']:6,} casos, media prevista {r['previsto']:.0%}, aconteceu {r['aconteceu']:.0%}")
print(f"  direcao (so quando o preco andou): skill {skill_dir:+.2%} contra {base_up:.0%} de sobe historico; "
      f"com vantagem >= limiar acerta o lado em {dir_hit:.1%} de {int(strong.sum()):,} casos")
print(f"  operando (B {B} x ATR, limiar {thr:.2f}, custos inclusos): {json.dumps(sm, ensure_ascii=False)}")
if len(by_day):
    print(f"  dias positivos: {(by_day > 0).mean():.0%} de {len(by_day)} dias com operacao")

emillion = None
team = ROOT / s.pasta_time / "team.json"
if team.exists():
    rows = [r for r in json.loads(team.read_text()) if r["megazord"].get("trades")]
    if rows:
        emillion = {"rodada": rows[-1]["round"], **rows[-1]["megazord"]}
        print(f"  Emillion (rodada {emillion['rodada']}, mesmos dias): {json.dumps(rows[-1]['megazord'], ensure_ascii=False)}")

out = ROOT / "reports"
out.mkdir(exist_ok=True)
(out / "analogos.json").write_text(json.dumps({
    "gerado": time.strftime("%Y-%m-%d %H:%M"), "config": cfg.__dict__, "barreira": B, "limiar": thr,
    "teste": {"dias": len(test_days), "de": str(test_days[0]), "ate": str(test_days[-1]), "previsoes": len(q),
              "brier": bs, "brier_climatologia": bs_c, "brier_clima_horario": bs_h,
              "skill": skill, "skill_horario": skill_h, "skill_direcao": skill_dir, "acerto_lado": dir_hit, "calibracao": rel, "operando": sm},
    "validacao": grid, "emillion": emillion}, ensure_ascii=False, indent=1, default=str))
print(f"\nrelatorio em reports/analogos.json  ({time.time() - t0:.0f}s)")
