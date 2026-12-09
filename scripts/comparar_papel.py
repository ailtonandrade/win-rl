"""Analogos (papel, ao vivo) contra o Emillion (conta demo), nos mesmos pregoes.

Analogos: logs/analogos_papel.jsonl (so entradas feitas ao vivo; as retroativas ficam de fora).
Emillion: negocios com o MAGIC do Emillion no MT5, em pontos (R$ / R$ 0,20 por ponto, 1 contrato).
Somente leitura.

  python scripts/comparar_papel.py [AAAA-MM-DD inicio]
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from winrl.backtest import POINT_VALUE_BRL  # noqa: E402
from winrl.broker import MAGIC  # noqa: E402

inicio = datetime.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else datetime(2026, 12, 8)
papel = ROOT / "logs" / "analogos_papel.jsonl"
rows = [json.loads(x) for x in papel.read_text(encoding="utf-8").splitlines() if x.strip()] if papel.exists() else []
an = pd.DataFrame([r for r in rows if not r.get("retroativo")])
an_dia = an.groupby("dia")["pts"].agg(["sum", "count"]) if len(an) else pd.DataFrame(columns=["sum", "count"])
an_dia.index = pd.to_datetime(an_dia.index).date if len(an_dia) else an_dia.index

import MetaTrader5 as mt5  # noqa: E402
if not mt5.initialize():
    raise SystemExit(f"initialize falhou: {mt5.last_error()}")
deals = mt5.history_deals_get(inicio, datetime.now() + timedelta(days=1)) or []
mt5.shutdown()
em = pd.DataFrame([{"dia": datetime.fromtimestamp(d.time).date(), "pts": (d.profit + d.commission + d.swap + getattr(d, "fee", 0.0)) / POINT_VALUE_BRL,
                    "saida": d.entry != 0} for d in deals if d.magic == MAGIC])
em_dia = em.groupby("dia").agg(sum=("pts", "sum"), count=("saida", "sum")) if len(em) else pd.DataFrame(columns=["sum", "count"])

dias = sorted({d for d in list(an_dia.index) + list(em_dia.index) if d >= inicio.date()})
if not dias:
    raise SystemExit("Ainda nao ha pregoes com negocios ao vivo de nenhum dos dois.")
tab = pd.DataFrame({"analogos": [an_dia["sum"].get(d, 0.0) for d in dias],
                    "neg_an": [int(an_dia["count"].get(d, 0)) for d in dias],
                    "emillion": [em_dia["sum"].get(d, 0.0) for d in dias],
                    "neg_em": [int(em_dia["count"].get(d, 0)) for d in dias]}, index=dias).round(0)
print(tab.to_string())
print()
for col in ("analogos", "emillion"):
    x = tab[col].to_numpy()
    eq = np.cumsum(x)
    dd = (np.maximum.accumulate(eq) - eq).max()
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 and x.std(ddof=1) > 0 else float("nan")
    print(f"{col:9s}: {x.sum():+8,.0f} pts em {len(x)} pregoes | dias positivos {(x > 0).mean():.0%} | "
          f"maior queda {dd:,.0f} | t {t:+.2f}")
print("\nt >= 2 por algumas semanas seria o primeiro sinal de vantagem real (alem da sorte).")
