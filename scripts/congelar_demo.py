"""Congela os campeoes atuais de um time de treino (padrao team_m5/) em team_demo/, que e o time usado pelo forward test (megazord_demo.ini).

Assim o treino pode continuar promovendo traders sem mudar o robo que esta sendo medido na demo.
Recongelar zera a comparacao: o relatorio deve ser lido a partir da data do congelamento (team_demo/congelado.json).
O TIMEFRAME e as FEATURES do megazord_demo.ini tem que ser os mesmos do time congelado (team_m5 = M5, grafico so).
Uso: python scripts/congelar_demo.py [pasta_do_time]
"""
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src, dst = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "team_m5"), ROOT / "team_demo"

if not any(src.glob("trader_*/champion.zip")):
    raise SystemExit(f"{src.name}/ ainda nao tem campeoes. Espere terminar a primeira rodada de treino.")
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("progress.json", "versions"))
hist = json.loads((src / "team.json").read_text()) if (src / "team.json").exists() else []
info = {"congelado_em": time.strftime("%Y-%m-%d %H:%M"), "origem": src.name, "rodada": hist[-1]["round"] if hist else None}
(dst / "congelado.json").write_text(json.dumps(info, indent=1))
print(f"campeoes da rodada {info['rodada']} de {src.name}/ congelados em team_demo/ ({info['congelado_em']})")
print("Reinicie a janela 'EMILLION demo' (ou espere ela reiniciar) para usar esta versao.")
print(f"Relatorio desta versao: python scripts\\relatorio_demo.py {info['congelado_em'][:10]}")
