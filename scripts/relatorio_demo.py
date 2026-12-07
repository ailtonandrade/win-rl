"""Resultado real do Emillion na conta DEMO (forward test) e checklist para ir pra conta real.

Le do MT5 os negocios com o MAGIC do Emillion. Somente leitura.
Uso: python scripts/relatorio_demo.py [AAAA-MM-DD inicio]
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from winrl.broker import MAGIC  # noqa: E402

# criterios minimos para considerar conta real (com 1 contrato)
MIN_PREGOES = 60
MIN_FATOR_LUCRO = 1.3
MIN_DIAS_POSITIVOS = 0.50
MIN_T_STAT = 2.0

inicio = datetime.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else datetime(2026, 1, 1)
if not mt5.initialize():
    raise SystemExit(f"initialize falhou: {mt5.last_error()}")
acc = mt5.account_info()
deals = mt5.history_deals_get(inicio, datetime.now() + timedelta(days=1)) or []
mt5.shutdown()

rows = [{"time": datetime.fromtimestamp(d.time), "symbol": d.symbol,
         "rs": d.profit + d.commission + d.swap + getattr(d, "fee", 0.0), "saida": d.entry != 0}
        for d in deals if d.magic == MAGIC]
if not rows:
    raise SystemExit("Nenhum negocio do Emillion na conta ainda.")
df = pd.DataFrame(rows)
dia = df.groupby(df["time"].dt.date)["rs"].sum()
trades = int(df["saida"].sum())
ganhos, perdas = dia[dia > 0].sum(), -dia[dia < 0].sum()
fator = ganhos / perdas if perdas else float("inf")
curva = dia.cumsum()
dd = float((curva.cummax() - curva).max())
t = float(dia.mean() / (dia.std(ddof=1) / np.sqrt(len(dia)))) if len(dia) > 1 and dia.std(ddof=1) > 0 else 0.0

print(f"Conta {acc.login} ({'DEMO' if acc.trade_mode == 0 else 'REAL'}) | desde {inicio:%Y-%m-%d}")
print(f"pregoes operados : {len(dia)}")
print(f"trades fechados  : {trades}")
print(f"resultado liquido: R$ {dia.sum():+,.2f}  (media R$ {dia.mean():+,.2f}/dia)")
print(f"dias positivos   : {(dia > 0).mean():.0%}")
print(f"fator de lucro   : {fator:.2f}")
print(f"pior sequencia   : R$ -{dd:,.2f} (drawdown maximo)")
print(f"pior dia         : R$ {dia.min():+,.2f}")
print(f"t da media diaria: {t:.2f}")
print("\nultimos 10 pregoes:")
for d, v in dia.tail(10).items():
    print(f"  {d}  R$ {v:+,.2f}")

checks = [
    (f"pelo menos {MIN_PREGOES} pregoes operados", len(dia) >= MIN_PREGOES),
    ("resultado liquido positivo", dia.sum() > 0),
    (f"fator de lucro >= {MIN_FATOR_LUCRO}", fator >= MIN_FATOR_LUCRO),
    (f"dias positivos >= {MIN_DIAS_POSITIVOS:.0%}", (dia > 0).mean() >= MIN_DIAS_POSITIVOS),
    (f"t da media diaria >= {MIN_T_STAT} (nao e sorte)", t >= MIN_T_STAT),
    ("drawdown maximo menor que o lucro total", dd < dia.sum()),
]
print("\nCHECKLIST PARA CONTA REAL")
for nome, ok in checks:
    print(f"  [{'OK' if ok else '  '}] {nome}")
print("\n=> " + ("PASSOU. Ainda assim: comece com 1 contrato e PERDA_MAX_DIA_RS baixa."
                if all(ok for _, ok in checks) else "AINDA NAO. Continue no demo."))
