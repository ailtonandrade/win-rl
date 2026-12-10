"""Analogos ao vivo em modo OBSERVACAO: preve a cada candle e opera so no papel (nenhuma ordem no MT5).

- no inicio de cada pregao: junta os candles novos do MT5 ao historico, escolhe barreira e limiar nos
  ultimos SELECAO pregoes (mesmo metodo do walk-forward) e monta a biblioteca com todo o passado;
- a cada candle fechado: chances de sobe / desce / lateral e a decisao no papel, com as mesmas regras do
  backtest (entra na abertura seguinte, stop e alvo na barreira, sai em H candles, zera no fim do dia);
- negocios fechados vao para logs/analogos_papel.jsonl; o estado atual (mapa do tempo do escritorio)
  para dashboard/data_analogos/vivo.json;
- os 5 meteorologistas do escritorio (COMENTARISTAS) opinam a cada candle, cada um do seu jeito e com o
  proprio papel, em dashboard/data_meteorologistas/. O papel oficial e do TIME no formato confirmacao:
  o Trovao (o analogo de sempre) propoe e so entra se pelo menos MIN_CONFIRMA colegas apostarem no mesmo
  lado; barreira e limiar sao escolhidos ja nesse formato. No walk-forward (meteorologistas_wf.py) ele ganhou
  um pouco menos que o Trovao sozinho, com 36% menos negocios e pior dia e queda maxima menores;
  a votacao por maioria e o veto perderam.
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
EQUIPE = ROOT / "dashboard" / "data_meteorologistas"   # bonecos do escritorio
CTX_SIMBOLOS = {"wdo": "WDO$N", "di": "DI1$N"}
# (nome, o que ele olha, config); o primeiro e o previsor oficial
COMENTARISTAS = [
    ("Trovao", "a ultima hora (propoe as entradas)", None),
    ("Moncao", "as ultimas 3 horas", AnalogConfig(janela=36)),
    ("El Nino", "a ultima hora + dolar e juros", AnalogConfig()),
    ("Rajada", "so a proxima meia hora", AnalogConfig(horizonte=6)),
    ("Neblina", "150 analogos (opiniao media)", AnalogConfig(vizinhos=150)),
]
MIN_CONFIRMA = 1            # colegas no mesmo lado do Trovao para o time entrar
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

    def candles(self, n=5000, simbolo=None):
        """Candles FECHADOS, no horario de Brasilia (mesma convencao do export e do demo)."""
        simbolo = simbolo or s.simbolo
        if simbolo != s.simbolo:
            self.mt5.symbol_select(simbolo, True)
        r = self.mt5.copy_rates_from_pos(simbolo, self.tf, 0, n)
        tick = self.mt5.symbol_info_tick(simbolo)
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


def parquet_de(simbolo):
    return ROOT / "data" / simbolo.replace("$", "_") / f"{s.timeframe}.parquet"


def atualizar_historico(fonte: Fonte):
    """Junta os candles do MT5 ao parquet do WIN e dos mercados de contexto (dolar e juros)."""
    for sym in [s.simbolo, *CTX_SIMBOLOS.values()]:
        novos, _ = fonte.candles(simbolo=sym)
        path = parquet_de(sym)
        if novos is None or not path.exists():
            log(f"MT5 sem candles de {sym} agora; segue com o historico salvo")
            continue
        old = pd.read_parquet(path)
        df = pd.concat([old, novos]).drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)
        if len(df) > len(old):
            df.to_parquet(path, index=False)
            log(f"historico: +{len(df) - len(old)} candles do MT5 ({path.relative_to(ROOT)})")


def com_contexto(df: pd.DataFrame, vivos: dict | None = None) -> pd.DataFrame:
    """Fechamento do dolar e do juro no candle do WIN (o ultimo ja fechado), do parquet + candles ao vivo."""
    df = df.sort_values("time").reset_index(drop=True)
    for key, sym in CTX_SIMBOLOS.items():
        src = pd.read_parquet(parquet_de(sym))[["time", "close"]]
        if vivos and vivos.get(key) is not None:
            src = pd.concat([src, vivos[key][["time", "close"]]]).drop_duplicates("time", keep="last")
        src = src.rename(columns={"close": f"{key}_close"}).sort_values("time")
        df = pd.merge_asof(df, src, on="time", direction="backward", tolerance=pd.Timedelta(minutes=15))
    return df


# ----------------------------------------------------------------------------- previsor
class Previsor:
    """Biblioteca de analogos com TODO o passado e (barreira, limiar) escolhidos como no walk-forward."""

    def __init__(self, hist: pd.DataFrame):
        self.hist = hist.sort_values("time").reset_index(drop=True)
        X = state(self.hist, cfg)
        vol = atr(self.hist).to_numpy()
        labels = {B: outcomes(self.hist, B * vol, cfg.horizonte) for B in BARREIRAS}
        entry = labels[BARREIRAS[0]] >= 0
        ctx = com_contexto(self.hist)
        self.membros = {}
        for nome, _, c in COMENTARISTAS[1:]:
            Xm = state(ctx, c) if nome == "El Nino" else X if c.janela == cfg.janela else state(self.hist, c)
            if c.horizonte != cfg.horizonte:  # sem desfecho no horizonte curto conta como lateral
                ym = {B: np.where((o := outcomes(self.hist, B * vol, c.horizonte)) < 0, 2, o) for B in BARREIRAS}
            else:
                ym = labels
            self.membros[nome] = (c, Xm, ym)
        dday = self.hist["time"].dt.date.to_numpy()
        days = np.array(sorted(set(dday)))
        sel_days = days[-SELECAO:]
        self.B, self.thr = self._escolher(X, vol, labels, entry, dday, days[:-SELECAO], sel_days)
        self.X, self.lab, self.entry = X, labels[self.B], entry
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
        viz = {}
        for nome, (c, Xm, ym) in self.membros.items():
            scm = Scaler(Xm[lib], c)
            viz[nome] = (c, ym) + neighbours(scm(Xm[lib]), scm(Xm.iloc[q]), c.vizinhos)
        rows = np.flatnonzero(lib)
        sel = self.hist[np.isin(dday, sel_days)]
        times = self.hist["time"].to_numpy()
        best = None
        for B in BARREIRAS:
            y = labels[B][rows]
            pr = forecast(y, idx, dist, np.bincount(y, minlength=3) / len(y), cfg)
            po = []
            for c, ym, im, dm in viz.values():
                yo = ym[B][rows]
                po.append(forecast(yo, im, dm, np.bincount(yo, minlength=3) / len(yo), c))
            for thr in LIMIARES:
                pc, _ = confirmar(pr, po, thr)
                probs = {times[r]: (pc[k], round(B * vol[r] / 5) * 5) for k, r in enumerate(q)}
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


# ----------------------------------------------------------------------------- comentaristas
class Comentaristas:
    """Os outros 4 meteorologistas: mesma barreira e limiar do time, cada um com o seu estado e a sua
    biblioteca. Cada um dos 5 (Trovao inclusive) tem um papel proprio, como se operasse sozinho."""

    def __init__(self, prev: Previsor):
        entry = prev.entry
        self.m = {}
        for nome, (c, X, ym) in prev.membros.items():
            sc = Scaler(X[entry], c)
            yl = ym[prev.B][entry]
            self.m[nome] = {"cfg": c, "sc": sc, "lib": sc(X[entry]), "y": yl, "clim": np.bincount(yl, minlength=3) / len(yl)}
        self.papeis = {nome: Papel(prev.thr, cfg.horizonte) for nome, _, _ in COMENTARISTAS}
        self.passos = {}   # indice do candle -> passo do episodio do escritorio

    def prever(self, recent, recent_ctx):
        out = {}
        for nome, m in self.m.items():
            X = state(recent_ctx if nome == "El Nino" else recent, m["cfg"]).iloc[[-1]]
            idx, dist = neighbours(m["lib"], m["sc"](X), m["cfg"].vizinhos)
            out[nome] = forecast(m["y"], idx, dist, m["clim"], m["cfg"])[0]
        return out


def voto(pr, thr):
    edge = pr[0] - pr[1]
    return 1 if edge >= thr else -1 if edge <= -thr else 0


def confirmar(pr, outros, thr):
    """Formato confirmacao: onde o Trovao aposta num lado e menos de MIN_CONFIRMA colegas concordam, a
    previsao vira lateral (nao entra). pr (n, 3), outros: lista de (n, 3). Devolve (pr, quantos concordam)."""
    e = pr[:, 0] - pr[:, 1]
    lider = np.where(e >= thr, 1, np.where(e <= -thr, -1, 0))
    a_favor = np.zeros(len(pr), int)
    for o in outros:
        eo = o[:, 0] - o[:, 1]
        a_favor += (np.where(eo >= thr, 1, np.where(eo <= -thr, -1, 0)) == lider) & (lider != 0)
    out = pr.copy()
    out[(lider != 0) & (a_favor < MIN_CONFIRMA)] = (0, 0, 1)
    return out, a_favor


def publicar_equipe(prev, papel, com, bars, fonte_txt):
    """Episodio ao vivo no formato do time do escritorio (os bonecos): data_meteorologistas/."""
    hm = lambda t: f"{pd.Timestamp(t):%H:%M}"  # noqa: E731
    hoje = str(bars["time"].iloc[-1].date())
    ix = {hm(t): i for i, t in enumerate(bars["time"])}
    trades = [{"side": t["lado"], "pts": t["pts"], "entry_time": hm(t["entrada_hora"]), "exit_time": hm(t["saida_hora"]),
               "exit_i": ix.get(hm(t["saida_hora"]), len(bars) - 1)} for t in papel.fechados if t["dia"] == hoje]
    steps = [com.passos[i] for i in sorted(com.passos) if i < len(bars)]
    resumo = {"pnl_pts": round(sum(t["pts"] for t in trades), 1), "trades": len(trades), "wins": int(sum(t["pts"] > 0 for t in trades))}
    ep = {"kind": "team", "day": hoje, "bars": [[hm(r.time), r.open, r.high, r.low, r.close] for r in bars.itertuples()],
          "steps": steps, "trades": trades, "next": None, "summary": resumo,
          "team": {"names": [n for n, _, _ in COMENTARISTAS], "olha": [o for _, o, _ in COMENTARISTAS], "enter": len(COMENTARISTAS)}}
    last = bars.iloc[-1]
    write_json(EQUIPE / "ep_live.json", ep)
    write_json(EQUIPE / "tick.json", {"t": hm(last["time"]), "o": last["open"], "h": last["high"], "l": last["low"],
                                      "c": last["close"], "server": datetime.now().strftime("%H:%M:%S"), "forming": False})
    write_json(EQUIPE / "index.json", {
        "mode": "ao_vivo", "title": "Emillion · meteorologistas", "config": {}, "metrics": [], "team": {},
        "episodes": [{"id": 1, "file": "ep_live.json", "day": hoje, **resumo, "bars": len(bars)}],
        "live": {"source": fonte_txt, "status": "comentando", "updated": datetime.now().strftime("%H:%M:%S"),
                 "closed": bool(flags(last["time"])[0]), "broker": None},
        "updated": time.time()})


# ----------------------------------------------------------------------------- loop
def novo_dia(hist):
    prev = Previsor(hist)
    log(f"previsor pronto: {prev.dias} pregoes de historico, barreira {prev.B} x ATR, limiar {prev.thr:.2f} "
        f"(escolhidos nos ultimos {SELECAO} pregoes)")
    prev.com = Comentaristas(prev)
    log(f"comentaristas prontos: {', '.join(n for n, _, _ in COMENTARISTAS)}")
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


def relatar(prev, papel, bar, pr, b, dia_pts, aberto, fonte_txt, bars, publicar, dec=None):
    acao = "sem sinal"
    if dec and not dec["entra"]:
        acao = f"Trovao queria {'COMPRAR' if dec['lado'] > 0 else 'VENDER'}, ninguem confirmou: fica de fora"
    elif papel.pending and papel.pending[0]:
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
        "acao": acao, "posicao": pos, "decisao": dec, "aberto": aberto and {**aberto, "entrada_hora": hm(aberto["entrada_hora"])},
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
            tr["modo"] = "confirmacao"
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")


def flags(t):
    hm = t.strftime("%H:%M")
    last = pd.Timestamp(f"{t.date()} {ULTIMO_CANDLE}").tz_localize(t.tz)
    return hm >= ULTIMO_CANDLE, t <= last - pd.Timedelta(minutes=ULTIMA_ENTRADA_MIN)


def rodar_dia(prev, papel, ctx, bars, fonte_txt, simulado, vivos=None):
    """Processa candles novos do dia; ctx = pregoes anteriores (contexto do estado)."""
    dia_pts = sum(t["pts"] for t in papel.fechados if t["dia"] == str(bars["time"].iloc[-1].date()))
    com = prev.com
    full_ctx = com_contexto(pd.concat([ctx, bars], ignore_index=True), vivos)
    for i in range(papel.vistos, len(bars)):
        bar = bars.iloc[i]
        recent = pd.concat([ctx, bars.iloc[:i + 1]], ignore_index=True)
        ultimo, cutoff = flags(bar["time"])
        pr, b = prev.prever(recent)
        outros = com.prever(recent, full_ctx.iloc[:len(ctx) + i + 1])
        pc = confirmar(np.asarray(pr)[None], [np.asarray(outros[n])[None] for n in outros], prev.thr)[0][0]
        tr_eq = []
        for nome, _, _ in COMENTARISTAS:
            pp, pm = (pr if nome == COMENTARISTAS[0][0] else outros[nome]), com.papeis[nome]
            pm.candle(bar, (pp, b), ultimo, cutoff)
            tr_eq.append((nome, pp, pm))
        fechados = papel.candle(bar, (pc, b), ultimo, cutoff)
        # a proposta do Trovao e quem confirmou: so conta com o time zerado (e quando ele decide entrar ou nao)
        lado, dec = voto(pr, prev.thr), None
        if lado and papel.pos == 0 and not ultimo:
            quem = [n for n in outros if voto(outros[n], prev.thr) == lado]
            dec = {"lado": lado, "confirmaram": quem, "entra": len(quem) >= MIN_CONFIRMA}
        for tr in fechados:
            dia_pts += tr["pts"]
            log(f"   negocio no papel: {'compra' if tr['lado'] > 0 else 'venda'} {tr['entrada']:,.0f} -> "
                f"{tr['saida']:,.0f} ({tr['motivo']}) {tr['pts']:+.0f} pts")
        gravar(fechados, simulado)
        aberto = None
        if papel.pos:
            aberto = {**papel.trade, "marcado_pts": round(papel.pos * (bar["close"] - papel.trade["entrada"]), 1)}
        relatar(prev, papel, bar, pr, b, dia_pts, aberto, fonte_txt, bars.iloc[:i + 1], i == len(bars) - 1, dec)
        hoje = str(bar["time"].date())
        tr = []
        for nome, pp, pm in tr_eq:
            real = sum(t["pts"] for t in pm.fechados if t["dia"] == hoje)
            tr.append({"p": [round(float(pp[2]), 3), round(float(pp[0]), 3), round(float(pp[1]), 3)], "want": voto(pp, prev.thr),
                       "pos": pm.pos, "unreal": round(pm.pos * (bar["close"] - pm.trade["entrada"]), 1) if pm.pos else 0.0,
                       "pnl": round(real, 1), "trades": sum(t["dia"] == hoje for t in pm.fechados)})
        wants = [t["want"] for t in tr]
        com.passos[i] = {"i": i, "pos": papel.pos, "unreal": aberto["marcado_pts"] if aberto else 0.0, "cum_pnl": round(dia_pts, 1),
                         "votes": {"long": wants.count(1), "short": wants.count(-1), "flat": wants.count(0)}, "tr": tr,
                         "decisao": dec}
    papel.vistos = len(bars)
    if simulado:
        log(f"   {'TIME':8s} {len(papel.fechados)} negocios {sum(t['pts'] for t in papel.fechados):+.0f} pts (oficial)")
        for nome, _, _ in COMENTARISTAS:
            fs = com.papeis[nome].fechados
            log(f"   {nome:8s} {len(fs)} negocios {sum(t['pts'] for t in fs):+.0f} pts (sozinho)")
    else:
        publicar_equipe(prev, papel, com, bars, fonte_txt)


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
    # conferencia: o mesmo dia pelo backtest oficial (com a confirmacao) tem que dar os mesmos negocios
    full_ctx = com_contexto(pd.concat([ctx, bars], ignore_index=True))
    probs = {}
    for i in range(len(bars)):
        pr, b = prev.prever(pd.concat([ctx, bars.iloc[:i + 1]], ignore_index=True))
        outros = prev.com.prever(pd.concat([ctx, bars.iloc[:i + 1]], ignore_index=True), full_ctx.iloc[:len(ctx) + i + 1])
        probs[bars["time"].iloc[i]] = (confirmar(np.asarray(pr)[None], [np.asarray(o)[None] for o in outros.values()], prev.thr)[0][0], b)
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
            vivos = {k: fonte.candles(300, sym)[0] for k, sym in CTX_SIMBOLOS.items()}
            rodar_dia(prev, papel, ctx, bars, "MT5 ao vivo (observacao)", False, vivos)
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
