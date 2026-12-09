"""Analogos ao vivo em modo OBSERVACAO: preve a cada candle e opera so no papel (nenhuma ordem no MT5).

- no inicio de cada pregao: junta os candles novos do MT5 ao historico, escolhe barreira e limiar nos
  ultimos SELECAO pregoes (mesmo metodo do walk-forward) e monta a biblioteca com todo o passado;
- a cada candle fechado: chances de sobe / desce / lateral e a decisao no papel, com as mesmas regras do
  backtest (entra na abertura seguinte, stop e alvo na barreira, sai em H candles, zera no fim do dia);
- negocios fechados vao para logs/analogos_papel.jsonl; o estado atual (mapa do tempo do escritorio)
  para dashboard/data_analogos/vivo.json.
  scripts/comparar_papel.py compara com o Emillion da conta demo, dia a dia.

  python scripts/analogos_ao_vivo.py                     (ao vivo, MT5 aberto)
  python scripts/analogos_ao_vivo.py --simular 2026-12-08  (replay de um pregao do historico, para conferir)
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from winrl import backtest  # noqa: E402
from winrl.analogos import (CLASSES, AnalogConfig, AnalogTrader, Scaler, atr, forecast, neighbours,  # noqa: E402
                            outcomes, state)
from winrl.data import load  # noqa: E402
from winrl.team import load_settings  # noqa: E402

BARREIRAS = [1.0, 1.5, 2.0, 3.0]
LIMIARES = [.05, .10, .15, .20, .25, .30]
MIN_TRADES_DIA = 0.5
SELECAO = 120
ULTIMO_CANDLE = "18:20"     # abertura do ultimo candle M5 do pregao: zera ali
ULTIMA_ENTRADA_MIN = 30     # sem entradas nos ultimos 30 minutos, igual ao backtest
FIM_PREGAO = "18:40"        # depois disso, sem candle novo, o dia esta encerrado
PAPEL = ROOT / "logs" / "analogos_papel.jsonl"
ESTADO = ROOT / "dashboard" / "data_analogos" / "vivo.json"   # o telao do escritorio le daqui
PLACAR_DESDE = "2026-12-09"  # primeiro pregao com o observador ligado desde a abertura
FONTE = None
CONTEXTO_DIAS = 5           # pregoes anteriores junto do dia, para o desenho e o gap do primeiro candle

p = argparse.ArgumentParser()
p.add_argument("--simular", help="AAAA-MM-DD: repete um pregao do historico em vez do MT5")
p.add_argument("--ini", default=str(ROOT / "megazord.ini"))
a = p.parse_args()
s = load_settings(Path(a.ini))
cfg = AnalogConfig()
PARQUET = ROOT / "data" / s.simbolo.replace("$", "_") / f"{s.timeframe}.parquet"


def log(msg):
    print(f"{datetime.now():%H:%M:%S}  {msg}", flush=True)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


# ----------------------------------------------------------------------------- MT5
class Fonte:
    def __init__(self):
        import MetaTrader5 as mt5
        self.mt5 = mt5
        if not mt5.initialize():
            raise SystemExit(f"Nao conectou no MT5: {mt5.last_error()} (o terminal esta aberto e logado?)")
        if not mt5.symbol_select(s.simbolo, True):
            raise SystemExit(f"Simbolo {s.simbolo} nao encontrado no MT5")
        self.tf = getattr(mt5, f"TIMEFRAME_{s.timeframe}")
        self.secs = 300 if s.timeframe == "M5" else 60

    def candles(self, n=5000):
        """Candles FECHADOS, no horario de Brasilia (mesma convencao do export e do demo)."""
        r = self.mt5.copy_rates_from_pos(s.simbolo, self.tf, 0, n)
        tick = self.mt5.symbol_info_tick(s.simbolo)
        if r is None or len(r) == 0 or tick is None:
            return None, None
        df = pd.DataFrame(r)
        df = df[df["time"] + self.secs <= tick.time]
        now = pd.to_datetime(int(tick.time), unit="s").tz_localize("America/Sao_Paulo")
        return pd.DataFrame({
            "time": pd.to_datetime(df["time"], unit="s").dt.tz_localize("America/Sao_Paulo").astype("datetime64[ms, America/Sao_Paulo]"),
            "open": df["open"], "high": df["high"], "low": df["low"], "close": df["close"],
            "volume": df["real_volume"].astype("uint64"), "trades": df["tick_volume"].astype("uint64"),
            "spread": df["spread"].astype("int32")}).reset_index(drop=True), now


def atualizar_historico(fonte: Fonte):
    """Junta os candles do MT5 ao parquet (o treino de RL fazia isso a cada rodada; agora esta pausado)."""
    novos, _ = fonte.candles()
    if novos is None:
        log("MT5 sem candles agora; segue com o historico salvo")
        return
    old = pd.read_parquet(PARQUET)
    df = pd.concat([old, novos]).drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)
    if len(df) > len(old):
        df.to_parquet(PARQUET, index=False)
        log(f"historico: +{len(df) - len(old)} candles do MT5 ({PARQUET.relative_to(ROOT)})")


# ----------------------------------------------------------------------------- previsor
class Previsor:
    """Biblioteca de analogos com TODO o passado e (barreira, limiar) escolhidos como no walk-forward."""

    def __init__(self, hist: pd.DataFrame):
        self.hist = hist.sort_values("time").reset_index(drop=True)
        X = state(self.hist, cfg)
        vol = atr(self.hist).to_numpy()
        labels = {B: outcomes(self.hist, B * vol, cfg.horizonte) for B in BARREIRAS}
        entry = labels[BARREIRAS[0]] >= 0
        dday = self.hist["time"].dt.date.to_numpy()
        days = np.array(sorted(set(dday)))
        sel_days = days[-SELECAO:]
        self.B, self.thr = self._escolher(X, vol, labels, entry, dday, days[:-SELECAO], sel_days)
        lib = entry
        self.scaler = Scaler(X[lib], cfg)
        self.lib = self.scaler(X[lib])
        self.y = labels[self.B][lib]
        self.clim = np.bincount(self.y, minlength=3) / len(self.y)
        self.dias = len(days)
        # para o mapa: o caminho que cada analogo fez depois (em ATR, a partir da entrada)
        self.rows = np.flatnonzero(lib)
        self.o, self.c = self.hist["open"].to_numpy(), self.hist["close"].to_numpy()
        self.vol, self.dday, self.time = vol, dday, self.hist["time"]

    def _escolher(self, X, vol, labels, entry, dday, lib_days, sel_days):
        lib = np.isin(dday, lib_days) & entry
        q = np.flatnonzero(np.isin(dday, sel_days) & entry)
        sc = Scaler(X[lib], cfg)
        idx, dist = neighbours(sc(X[lib]), sc(X.iloc[q]), cfg.vizinhos)
        rows = np.flatnonzero(lib)
        sel = self.hist[np.isin(dday, sel_days)]
        times = self.hist["time"].to_numpy()
        best = None
        for B in BARREIRAS:
            y = labels[B][rows]
            pr = forecast(y, idx, dist, np.bincount(y, minlength=3) / len(y), cfg)
            probs = {times[r]: (pr[k], round(B * vol[r] / 5) * 5) for k, r in enumerate(q)}
            for thr in LIMIARES:
                sm = backtest.run(sel, AnalogTrader(probs, thr, cfg.horizonte)).summary()
                if sm["trades"] and sm["trades/dia"] >= MIN_TRADES_DIA and (best is None or sm["total pts"] > best[2]):
                    best = (B, thr, sm["total pts"])
        return (best[0], best[1]) if best else (2.0, .20)

    def prever(self, recent: pd.DataFrame):
        """Chances (sobe, desce, lateral) e barreira em pontos para o ULTIMO candle de recent."""
        X = state(recent, cfg).iloc[[-1]]
        idx, dist = neighbours(self.lib, self.scaler(X), cfg.vizinhos)
        pr = forecast(self.y, idx, dist, self.clim, cfg)[0]
        self.ultimos = idx[0]
        return pr, round(self.B * float(atr(recent).iloc[-1]) / 5) * 5

    def analogos(self, n=12):
        """Os n analogos mais parecidos da ultima previsao: quando foi, o desfecho e o caminho depois."""
        out = []
        for k in self.ultimos[:n]:
            r = self.rows[k]
            e, v, path = self.o[r + 1], self.vol[r], []
            for j in range(r + 1, min(len(self.c), r + 1 + cfg.horizonte)):
                if self.dday[j] != self.dday[r]:
                    break
                path.append(round(float((self.c[j] - e) / v), 2))
            out.append({"quando": f"{self.time.iat[r]:%d/%m/%y %H:%M}", "desfecho": CLASSES[int(self.y[k])], "caminho": path})
        return out


# ----------------------------------------------------------------------------- operacao no papel
@dataclass
class Papel:
    """As regras de backtest.run, candle a candle (o backtest decide o fim do dia pelo ultimo candle
    dos dados, que ao vivo ainda nao existe)."""
    thr: float
    horizon: int
    costs: backtest.Costs = field(default_factory=backtest.Costs)
    pos: int = 0
    trade: dict | None = None
    pending: tuple | None = None   # (lado, barreira) ou (0, None) para zerar
    held: int = 0
    fechados: list = field(default_factory=list)

    def _close(self, t, price, reason):
        tr = self.trade
        tr.update(saida_hora=str(t), saida=float(price), motivo=reason,
                  pts=round(tr["lado"] * (price - tr["entrada"]) - 2 * self.costs.per_side, 1))
        self.fechados.append(tr)
        self.pos, self.trade = 0, None
        return tr

    def candle(self, bar, prev, ultimo: bool, cutoff: bool):
        """bar: candle fechado agora; prev: (chances, barreira) dele ou None. Devolve negocios fechados."""
        out = []
        t, o, h, lo, c = bar["time"], bar["open"], bar["high"], bar["low"], bar["close"]
        if self.pending is not None:
            side, b = self.pending
            if self.pos != 0 and side != self.pos:
                out.append(self._close(t, o, "sinal" if side else "tempo"))
            if side != 0 and self.pos == 0 and cutoff:
                self.trade = {"dia": str(t.date()), "lado": side, "entrada_hora": str(t), "entrada": float(o),
                              "stop": float(o - side * b), "alvo": float(o + side * b), "barreira": b}
                self.pos, self.held = side, 0
            self.pending = None
        if self.pos != 0:
            tr = self.trade
            hit_sl = lo <= tr["stop"] if self.pos > 0 else h >= tr["stop"]
            hit_tp = h >= tr["alvo"] if self.pos > 0 else lo <= tr["alvo"]
            if hit_sl:
                out.append(self._close(t, min(tr["stop"], o) if self.pos > 0 else max(tr["stop"], o), "stop"))
            elif hit_tp:
                out.append(self._close(t, tr["alvo"], "alvo"))
        if ultimo:
            if self.pos != 0:
                out.append(self._close(t, c, "fim do dia"))
            return out
        if self.pos != 0:
            self.held += 1
            if self.held >= self.horizon:
                self.pending = (0, None)
        elif prev is not None:
            pr, b = prev
            edge = pr[0] - pr[1]
            if abs(edge) >= self.thr:
                self.pending = (1 if edge > 0 else -1, b)
        return out


# ----------------------------------------------------------------------------- loop
def novo_dia(hist):
    prev = Previsor(hist)
    log(f"previsor pronto: {prev.dias} pregoes de historico, barreira {prev.B} x ATR, limiar {prev.thr:.2f} "
        f"(escolhidos nos ultimos {SELECAO} pregoes)")
    return prev, Papel(prev.thr, cfg.horizonte)


def placar(desde=PLACAR_DESDE):
    """Pontos por pregao, so ao vivo: analogos no papel (sem retroativos) e Emillion na conta demo (MT5)."""
    an = {}
    if PAPEL.exists():
        for line in PAPEL.read_text(encoding="utf-8").splitlines():
            if line.strip() and not (t := json.loads(line)).get("retroativo") and t["dia"] >= desde:
                an[t["dia"]] = an.get(t["dia"], 0.0) + t["pts"]
    em = {}
    if FONTE is not None:
        from winrl.backtest import POINT_VALUE_BRL
        from winrl.broker import MAGIC
        deals = FONTE.mt5.history_deals_get(datetime.fromisoformat(desde), datetime.now() + pd.Timedelta(days=1)) or []
        for d in deals:
            if d.magic == MAGIC:
                dia = f"{datetime.fromtimestamp(d.time):%Y-%m-%d}"
                em[dia] = em.get(dia, 0.0) + (d.profit + d.commission + d.swap + getattr(d, "fee", 0.0)) / POINT_VALUE_BRL
    dias = sorted(set(an) | set(em))
    return {"desde": desde, "dias": [{"dia": d, "analogos": round(an.get(d, 0.0)), "emillion": round(em.get(d, 0.0))} for d in dias],
            "analogos": round(sum(an.values())), "emillion": round(sum(em.values()))}


def relatar(prev, papel, bar, pr, b, dia_pts, aberto, fonte_txt, bars, publicar):
    acao = "sem sinal"
    if papel.pending and papel.pending[0]:
        acao = f"{'COMPRA' if papel.pending[0] > 0 else 'VENDE'} no papel na abertura (stop/alvo {papel.pending[1]:.0f})"
    elif papel.pending:
        acao = "zera no papel (tempo esgotado)"
    pos = {0: "zerado", 1: "comprado", -1: "vendido"}[papel.pos]
    log(f"{bar['time']:%H:%M}  preco {bar['close']:,.0f}  sobe {pr[0]:.0%} desce {pr[1]:.0%} lateral {pr[2]:.0%}  "
        f"-> {acao} | papel {pos}, dia {dia_pts:+.0f} pts")
    if not publicar:  # recuperando candles atrasados: so o ultimo vai para o mapa
        return
    hm = lambda t: f"{pd.Timestamp(t):%H:%M}"  # noqa: E731
    hoje = str(bar["time"].date())
    write_json(ESTADO, {
        "updated": time.time(), "atualizado": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "fonte": fonte_txt,
        "dia": hoje, "candle": hm(bar["time"]), "preco": bar["close"], "encerrado": bool(flags(bar["time"])[0]),
        "chances": dict(zip(CLASSES, map(float, pr))), "clima": dict(zip(CLASSES, map(float, prev.clim))),
        "barreira_pts": b, "barreira_atr": prev.B, "limiar": prev.thr, "horizonte": cfg.horizonte,
        "acao": acao, "posicao": pos, "aberto": aberto and {**aberto, "entrada_hora": hm(aberto["entrada_hora"])},
        "dia_pts": dia_pts, "atr": float(atr(bars).iloc[-1]) if len(bars) else None,
        "bars": [[hm(r.time), r.open, r.high, r.low, r.close] for r in bars.itertuples()],
        "negocios": [{**t, "entrada_hora": hm(t["entrada_hora"]), "saida_hora": hm(t["saida_hora"])}
                     for t in papel.fechados if t["dia"] == hoje],
        "analogos": prev.analogos(), "placar": placar() if FONTE is not None else None})


INICIO = pd.Timestamp.now(tz="America/Sao_Paulo")


def ja_gravados():
    if not PAPEL.exists():
        return set()
    return {json.loads(line)["entrada_hora"] for line in PAPEL.read_text(encoding="utf-8").splitlines() if line.strip()}


def gravar(fechados, simulado):
    """Um negocio por entrada: reiniciar no meio do dia reprocessa os candles, mas nao duplica.
    Entradas de antes do observador ligar ficam marcadas como retroativas (nao contam como ao vivo)."""
    if simulado or not fechados:
        return
    seen = ja_gravados()
    with PAPEL.open("a", encoding="utf-8") as f:
        for tr in fechados:
            if tr["entrada_hora"] in seen:
                continue
            tr["retroativo"] = bool(pd.Timestamp(tr["entrada_hora"]) < INICIO - pd.Timedelta(minutes=10))
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")


def flags(t):
    hm = t.strftime("%H:%M")
    last = pd.Timestamp(f"{t.date()} {ULTIMO_CANDLE}").tz_localize(t.tz)
    return hm >= ULTIMO_CANDLE, t <= last - pd.Timedelta(minutes=ULTIMA_ENTRADA_MIN)


def rodar_dia(prev, papel, ctx, bars, fonte_txt, simulado):
    """Processa candles novos do dia; ctx = pregoes anteriores (contexto do estado)."""
    dia_pts = sum(t["pts"] for t in papel.fechados if t["dia"] == str(bars["time"].iloc[-1].date()))
    for i in range(papel.vistos, len(bars)):
        bar = bars.iloc[i]
        recent = pd.concat([ctx, bars.iloc[:i + 1]], ignore_index=True)
        ultimo, cutoff = flags(bar["time"])
        pr, b = prev.prever(recent)
        fechados = papel.candle(bar, (pr, b), ultimo, cutoff)
        for tr in fechados:
            dia_pts += tr["pts"]
            log(f"   negocio no papel: {'compra' if tr['lado'] > 0 else 'venda'} {tr['entrada']:,.0f} -> "
                f"{tr['saida']:,.0f} ({tr['motivo']}) {tr['pts']:+.0f} pts")
        gravar(fechados, simulado)
        aberto = None
        if papel.pos:
            aberto = {**papel.trade, "marcado_pts": round(papel.pos * (bar["close"] - papel.trade["entrada"]), 1)}
        relatar(prev, papel, bar, pr, b, dia_pts, aberto, fonte_txt, bars.iloc[:i + 1], i == len(bars) - 1)
    papel.vistos = len(bars)


def simular(dia: str):
    df = load(s.simbolo, s.timeframe).sort_values("time").reset_index(drop=True)
    d = pd.Timestamp(dia).date()
    dday = df["time"].dt.date
    hist = df[dday < d].reset_index(drop=True)
    bars = df[dday == d].reset_index(drop=True)
    if bars.empty:
        raise SystemExit(f"{dia} nao esta no historico")
    prev, papel = novo_dia(hist)
    papel.vistos = 0
    ctx = hist[hist["time"].dt.date.isin(sorted(hist["time"].dt.date.unique())[-CONTEXTO_DIAS:])]
    rodar_dia(prev, papel, ctx, bars, f"replay {dia}", True)
    # conferencia: o mesmo dia pelo backtest oficial tem que dar os mesmos negocios
    probs = {}
    for i in range(len(bars)):
        probs[bars["time"].iloc[i]] = prev.prever(pd.concat([ctx, bars.iloc[:i + 1]], ignore_index=True))
    ref = backtest.run(bars, AnalogTrader(probs, prev.thr, cfg.horizonte)).frame()
    mine = [t["pts"] for t in papel.fechados]
    ok = len(ref) == len(mine) and np.allclose(sorted(ref["pts"]) if len(ref) else [], sorted(mine))
    log(f"conferencia com o backtest: papel {len(mine)} negocios {sum(mine):+.0f} pts | backtest {len(ref)} negocios "
        f"{ref['pts'].sum() if len(ref) else 0:+.0f} pts -> {'IGUAL' if ok else 'DIFERENTE'}")


def ao_vivo():
    global FONTE
    fonte = FONTE = Fonte()
    prev = papel = None
    dia_atual = None
    log("analogos em OBSERVACAO: nenhuma ordem e enviada ao MT5")
    while True:
        try:
            df, agora = fonte.candles()
        except Exception as e:  # MT5 reiniciando: tenta de novo
            log(f"erro lendo o MT5: {e}")
            time.sleep(30)
            continue
        if df is None or df.empty:
            time.sleep(10)
            continue
        hoje = df["time"].iloc[-1].date()
        if hoje != dia_atual:
            atualizar_historico(fonte)
            full = load(s.simbolo, s.timeframe).sort_values("time").reset_index(drop=True)
            hist = full[full["time"].dt.date < hoje].reset_index(drop=True)
            prev, papel = novo_dia(hist)
            papel.vistos = 0
            ctx_days = sorted(hist["time"].dt.date.unique())[-CONTEXTO_DIAS:]
            ctx = hist[hist["time"].dt.date.isin(ctx_days)].reset_index(drop=True)
            dia_atual = hoje
        bars = df[df["time"].dt.date == hoje].reset_index(drop=True)
        if len(bars) > papel.vistos:
            rodar_dia(prev, papel, ctx, bars, "MT5 ao vivo (observacao)", False)
        elif agora.strftime("%H:%M") >= FIM_PREGAO and papel.pos:
            # o ultimo candle nao veio (dia especial): zera pelo ultimo preco
            last = bars.iloc[-1]
            tr = papel._close(last["time"], last["close"], "fim do dia")
            gravar([tr], False)
            log(f"   pregao encerrado sem o ultimo candle: zerado no papel {tr['pts']:+.0f} pts")
        time.sleep(5)


if a.simular:
    simular(a.simular)
else:
    ao_vivo()
