"""Carrega dados no formato canonico e separa treino / validacao / teste por DATA."""
from pathlib import Path

import pandas as pd

from .synthetic import make_days

ROOT = Path(__file__).resolve().parents[1]


TF_MINUTES = {"M1": 1, "M5": 5, "M15": 15}
# outros mercados que puxam o indice: entram como colunas <chave>_close alinhadas no horario do WIN
CONTEXTO = {"wdo": "WDO$N", "di": "DI1$N", "ind": "IND$N"}


def add_context(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Junta o fechamento de cada mercado de CONTEXTO no candle do WIN (o ultimo ja fechado, nunca do futuro)."""
    df = df.sort_values("time").reset_index(drop=True)
    for key, sym in CONTEXTO.items():
        path = ROOT / "data" / sym.replace("$", "_") / f"{timeframe}.parquet"
        if not path.exists():
            raise SystemExit(f"falta {path.relative_to(ROOT)}: rode scripts/export_rates.py {sym} {timeframe}")
        ctx = pd.read_parquet(path)[["time", "close"]].rename(columns={"close": f"{key}_close"}).sort_values("time")
        df = pd.merge_asof(df, ctx, on="time", direction="backward",
                           tolerance=pd.Timedelta(minutes=3 * TF_MINUTES[timeframe]))
    return df


def load(source: str, timeframe: str = "M1", context: bool = False) -> pd.DataFrame:
    if source in ("random", "momentum"):
        return make_days(240, kind=source, seed=42)
    df = pd.read_parquet(ROOT / "data" / source.replace("$", "_") / f"{timeframe}.parquet")
    # so pregoes completos (o primeiro do export comeca no meio, o de hoje pode estar aberto)
    size = df.groupby(df["time"].dt.date)["time"].transform("size")
    df = df[size >= 500 // TF_MINUTES[timeframe]].reset_index(drop=True)
    return add_context(df, timeframe) if context else df


def split(df: pd.DataFrame, train=0.6, val=0.15):
    days = sorted(df["time"].dt.date.unique())
    a, b = int(len(days) * train), int(len(days) * (train + val))
    pick = lambda ds: df[df["time"].dt.date.isin(set(ds))].reset_index(drop=True)  # noqa: E731
    return pick(days[:a]), pick(days[a:b]), pick(days[b:])
