"""Compara times (ex.: so o grafico x grafico + contexto) jogando os MESMOS pregoes de validacao e teste.

Cada time usa as proprias entradas (FEATURES) e os proprios campeoes. A votacao e as regras sao as do ini de cada um.
Uso: python scripts/comparar_times.py megazord.ini megazord_m5x.ini
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO  # noqa: E402

from winrl.env import WinDayTradeEnv  # noqa: E402
from winrl.team import load_settings, play_days, probs_fn, splits, team  # noqa: E402


def avalia(ini: Path):
    s = load_settings(ini)
    trs = team(s)
    if not all(t.champion.exists() for t in trs):
        return s, None
    fns = [probs_fn(PPO.load(t.champion, device="cpu")) for t in trs]
    _, val, test = splits(s)
    out = {"rodadas": len(trs[0].history), "promocoes": sum(sum(r["promoted"] for r in t.history) for t in trs)}
    for nome, df in (("validacao", val), ("teste", test)):
        base = WinDayTradeEnv(df, s.env, random_days=False)
        mz, _ = play_days(base, fns, [t.name for t in trs], s, list(range(len(base.days))))
        sm = mz.summary("EMILLION")
        n = len(base.days)
        out[nome] = {"pregoes": n, "pts": sm.get("total pts", 0), "pts_dia": round(sm.get("total pts", 0) / n, 1),
                     "trades": sm.get("trades", 0), "acerto": sm.get("acerto")}
    return s, out


if __name__ == "__main__":
    inis = [Path(a) for a in sys.argv[1:]] or [ROOT / "megazord.ini", ROOT / "megazord_m5x.ini"]
    for ini in inis:
        s, r = avalia(ini.resolve())
        print(f"\n== {ini.name}: {s.timeframe}, entradas '{s.features}', time {s.pasta_time}")
        if r is None:
            print("   ainda sem campeoes")
            continue
        print(f"   {r['rodadas']} rodadas, {r['promocoes']} promocoes")
        for k in ("validacao", "teste"):
            v = r[k]
            print(f"   {k:9}: {v['pts']:+8.0f} pts em {v['pregoes']} pregoes ({v['pts_dia']:+.1f}/dia), {v['trades']} trades, acerto {v['acerto']}")
    print("\nVale o TESTE (pregoes que nenhum dos times usou para estudar nem para promover).")
