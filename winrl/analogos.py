"""Previsao por analogos, o metodo antigo da meteorologia adaptado ao WIN.

O meteorologista procurava no arquivo os dias em que a atmosfera estava parecida com hoje e via
o que veio depois. Aqui o "estado da atmosfera" e o desenho dos ultimos candles mais onde o preco
esta dentro do dia; os analogos sao os K candles mais parecidos do PASSADO, e a previsao e a
frequencia do que aconteceu depois deles: tocou +B antes de -B (sobe), o contrario (desce) ou
nenhum dos dois em H candles (lateral).

A previsao sai em probabilidade e e julgada com a regua da meteorologia: Brier contra a
climatologia (o chute que so conhece as frequencias historicas) e calibracao (quando diz 60%,
acontece 6 em 10?).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

CLASSES = ("sobe", "desce", "lateral")


@dataclass
class AnalogConfig:
    janela: int = 12          # candles de desenho no estado (12 x M5 = 1 hora)
    vizinhos: int = 50        # quantos analogos por previsao
    horizonte: int = 12       # candles para a barreira ser tocada
    suavizacao: float = 10.0  # analogos "fantasmas" com a climatologia: segura previsoes de poucos casos
    peso_desenho: float = 4.0  # variancia total do bloco de desenho (o resto pesa 1 por coluna)


def atr(df: pd.DataFrame) -> pd.Series:
    return (df["high"] - df["low"]).rolling(20, min_periods=1).mean().clip(lower=5.0)


def state(df: pd.DataFrame, cfg: AnalogConfig) -> pd.DataFrame:
    """Estado de cada candle, so com o que ja se sabe no fechamento dele."""
    df = df.sort_values("time").reset_index(drop=True)
    day = df["time"].dt.date
    vol = atr(df)
    ret = (df["close"].diff() / vol).clip(-4, 4).fillna(0.0)
    cols = {f"r{k}": ret.shift(k).fillna(0.0) for k in range(cfg.janela)}
    g = df.groupby(day)
    day_open = g["open"].transform("first")
    prev_close = g["close"].last().shift(1)
    cols["hora"] = (df["time"] - g["time"].transform("first")).dt.total_seconds() / 3600.0
    cols["vs_abertura"] = ((df["close"] - day_open) / vol).clip(-15, 15)
    cols["vs_maxima"] = ((df["close"] - g["high"].cummax()) / vol).clip(-15, 0)
    cols["vs_minima"] = ((df["close"] - g["low"].cummin()) / vol).clip(0, 15)
    cols["gap"] = ((day_open - day.map(prev_close)) / vol).clip(-15, 15).fillna(0.0)
    # "frente fria" vinda de fora: dolar e juros (so quando o df vem com contexto, ver data.add_context)
    for key in ("wdo", "di"):
        if f"{key}_close" in df:
            px = df[f"{key}_close"].ffill()
            unit = px.diff().rolling(100, min_periods=20).std().replace(0, np.nan)
            for k in (3, 12):
                cols[f"{key}_{k}"] = (px.diff(k) / unit).clip(-8, 8).fillna(0.0)
    return pd.DataFrame(cols)


def outcomes(df: pd.DataFrame, barrier, horizon: int, last_entry_minutes=30) -> np.ndarray:
    """0 sobe / 1 desce / 2 lateral / -1 sem entrada, entrando na abertura do candle seguinte.

    barrier: pontos fixos ou um array por candle (ex.: multiplo do ATR, para a volatilidade de cada epoca).
    Se +B e -B cabem no mesmo candle, conta como desce (pessimista, igual ao backtest)."""
    df = df.sort_values("time").reset_index(drop=True)
    o, h, l = (df[k].to_numpy(np.float64) for k in ("open", "high", "low"))
    t = df["time"]
    day = t.dt.date.to_numpy()
    last = t.groupby(day).transform("max")
    can = (t.shift(-1) <= last - pd.Timedelta(minutes=last_entry_minutes)).to_numpy()
    y = np.full(len(df), -1, np.int8)
    n = len(df)
    bar = np.broadcast_to(np.asarray(barrier, np.float64), (n,))
    for i in range(n - 1):
        if not can[i] or day[i + 1] != day[i]:
            continue
        e = o[i + 1]
        y[i] = 2
        for j in range(i + 1, min(n, i + 1 + horizon)):
            if day[j] != day[i]:
                break
            if l[j] <= e - bar[i]:
                y[i] = 1
                break
            if h[j] >= e + bar[i]:
                y[i] = 0
                break
    return y


class Scaler:
    def __init__(self, X: pd.DataFrame, cfg: AnalogConfig):
        self.mu, self.sd = X.mean(), X.std().replace(0, 1.0)
        pattern = [c for c in X.columns if c.startswith("r")]
        self.w = pd.Series(1.0, index=X.columns)
        self.w[pattern] = np.sqrt(cfg.peso_desenho / len(pattern))

    def __call__(self, X: pd.DataFrame) -> torch.Tensor:
        return torch.as_tensor((((X - self.mu) / self.sd) * self.w).to_numpy(np.float32))


def neighbours(lib: torch.Tensor, query: torch.Tensor, k: int, chunk=2048):
    """Indices e distancias dos k analogos de cada consulta (forca bruta em blocos)."""
    idx, dist = [], []
    for s in range(0, len(query), chunk):
        d = torch.cdist(query[s:s + chunk], lib)
        v, i = torch.topk(d, k, largest=False)
        idx.append(i)
        dist.append(v)
    return torch.cat(idx).numpy(), torch.cat(dist).numpy()


def forecast(lib_y: np.ndarray, idx: np.ndarray, dist: np.ndarray, clim: np.ndarray, cfg: AnalogConfig) -> np.ndarray:
    """Probabilidades (sobe, desce, lateral): analogos mais parecidos pesam mais, puxadas para a climatologia."""
    w = 1.0 / (dist + 1e-3)
    w = w / w.sum(1, keepdims=True) * cfg.vizinhos
    onehot = np.eye(3)[lib_y[idx]]                     # (n, k, 3)
    counts = (onehot * w[..., None]).sum(1)
    return (counts + cfg.suavizacao * clim) / (cfg.vizinhos + cfg.suavizacao)


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(((p - np.eye(3)[y]) ** 2).sum(1).mean())


def reliability(p_up: np.ndarray, hit: np.ndarray, bins=(0, .2, .3, .4, .5, .6, 1.0)):
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p_up >= a) & (p_up < b)
        if m.sum():
            rows.append({"faixa": f"{a:.0%}-{b:.0%}", "casos": int(m.sum()),
                         "previsto": round(float(p_up[m].mean()), 3), "aconteceu": round(float(hit[m].mean()), 3)})
    return rows


class AnalogTrader:
    """Estrategia para o backtest: entra quando a vantagem prevista (sobe - desce) passa do limiar,
    com stop e alvo nas barreiras, e zera se nada acontecer em H candles."""

    def __init__(self, probs: dict, threshold: float, horizon: int):
        """probs: horario do candle -> (probabilidades, barreira em pontos daquele candle)."""
        self.probs, self.thr, self.h = probs, threshold, horizon

    def reset(self, day):
        self.held = 0

    def __call__(self, d, i, pos):
        from .backtest import Order
        if pos != 0:
            self.held += 1
            return Order(0) if self.held >= self.h else None
        self.held = 0
        got = self.probs.get(d["time"].iloc[i])
        if got is None:
            return None
        p, b = got
        edge = p[0] - p[1]
        if abs(edge) < self.thr:
            return None
        return Order(1 if edge > 0 else -1, sl_pts=b, tp_pts=b)
