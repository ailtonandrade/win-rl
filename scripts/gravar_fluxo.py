"""Grava o fluxo de ordens do pregao (a Clear so guarda ~1 dia de ticks e nenhum book no MT5).

Roda sem parar junto com o autostart. Somente leitura, nunca manda ordem.
- ticks de negocio (preco, lotes, agressor comprador/vendedor) do contrato vigente de cada ativo,
  salvos a cada poucos minutos em data/fluxo/<ATIVO>/ticks_AAAA-MM-DD.parquet;
- fotos do book (NIVEIS_BOOK de cada lado) a cada segundo com o mercado aberto,
  em data/fluxo/<ATIVO>/book_AAAA-MM-DD.parquet;
- a cada segundo, um retrato ao vivo (book + ultimos negocios + saldo de agressao) do AO_VIVO
  em dashboard/data_fluxo/<ATIVO>.json, para a TV de book do escritorio.
Uso: python scripts/gravar_fluxo.py [ATIVO ...]   (padrao: WIN WDO)
"""
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "fluxo"
PREFIXES = sys.argv[1:] or ["WIN", "WDO"]
NIVEIS_BOOK = 10
SALVAR_A_CADA = 120          # segundos entre gravacoes em disco
ABERTURA, FECHAMENTO = (8, 55), (18, 35)   # horario do servidor em que o book e fotografado
AO_VIVO = "WIN"
VIVO = ROOT / "dashboard" / "data_fluxo"
FITA = 40                    # negocios mais recentes mandados pro painel
JANELA_MS = 5 * 60 * 1000    # saldo de agressao recente


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def connect():
    while not mt5.initialize():
        log(f"MT5 indisponivel ({mt5.last_error()}), tentando de novo em 30s")
        time.sleep(30)


def contract(prefix):
    now = time.time()
    cs = sorted((x for x in (mt5.symbols_get(f"{prefix}*") or []) if x.expiration_time > now and "$" not in x.name and "@" not in x.name
                 and x.name[len(prefix):len(prefix) + 1].isalpha()), key=lambda x: x.expiration_time)
    if not cs:
        return None
    mt5.symbol_select(cs[0].name, True)
    return cs[0].name


def write(path: Path, df: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


class Ativo:
    def __init__(self, prefix):
        self.prefix, self.symbol, self.day = prefix, None, None
        self.ticks, self.last_msc, self.book_rows, self.book_on = None, 0, [], False
        self.book = ([], [])
        self.live_msc, self.saldo_dia, self.recent = 0, 0.0, []   # recent: [msc, preco, lotes, agressor]
        self.perfil, self.abertura = {}, None   # preco -> [lotes agressao compradora, vendedora, outros]

    def _day_files(self, day):
        d = OUT / self.prefix
        return d / f"ticks_{day}.parquet", d / f"book_{day}.parquet"

    def refresh_contract(self):
        sym = contract(self.prefix)
        if sym and sym != self.symbol:
            if self.book_on and self.symbol:
                mt5.market_book_release(self.symbol)
            self.symbol, self.book_on = sym, bool(mt5.market_book_add(sym))
            log(f"{self.prefix}: contrato {sym} (book {'ok' if self.book_on else 'indisponivel'})")

    def server_now(self):
        t = mt5.symbol_info_tick(self.symbol) if self.symbol else None
        # logo apos selecionar o simbolo o MT5 devolve horario zero
        return datetime.fromtimestamp(t.time, tz=timezone.utc) if t and t.time > 1_000_000_000 else None

    def start_day(self, day):
        self.flush()
        self.day, self.book_rows = day, []
        tf, _ = self._day_files(day)
        self.ticks = pd.read_parquet(tf) if tf.exists() else None
        self.last_msc = int(self.ticks["time_msc"].max()) if self.ticks is not None and len(self.ticks) else 0
        self.live_msc, self.recent = self.last_msc, []
        self.saldo_dia = float((self.ticks["agressor"] * self.ticks["volume_real"]).sum()) if self.last_msc else 0.0
        self.perfil, self.abertura = {}, None
        if self.last_msc:
            self.abertura = float(self.ticks["last"].iloc[0])
            self._somar_perfil(self.ticks["last"].to_numpy(), self.ticks["volume_real"].to_numpy(), self.ticks["agressor"].to_numpy())

    def _somar_perfil(self, price, vol, agr):
        g = pd.DataFrame({"p": price, "v": vol, "a": agr}).groupby(["p", "a"])["v"].sum()
        for (pr, a), v in g.items():
            lv = self.perfil.setdefault(float(pr), [0.0, 0.0, 0.0])
            lv[0 if a > 0 else 1 if a < 0 else 2] += float(v)

    def pull_ticks(self, now):
        start = datetime.fromtimestamp(self.last_msc / 1000, tz=timezone.utc) if self.last_msc else now.replace(hour=0, minute=0, second=0, microsecond=0)
        r = mt5.copy_ticks_range(self.symbol, start, now.replace(hour=23, minute=59), mt5.COPY_TICKS_TRADE)
        if r is None or not len(r):
            return 0
        df = pd.DataFrame(r)[["time_msc", "last", "volume_real", "flags"]]
        df["agressor"] = np.where(df["flags"] & mt5.TICK_FLAG_BUY, 1, np.where(df["flags"] & mt5.TICK_FLAG_SELL, -1, 0)).astype("int8")
        df["simbolo"] = self.symbol
        # varios negocios iguais no mesmo milissegundo sao legitimos: so descarta o que ja foi gravado
        df = df[df["time_msc"] > self.last_msc]
        if df.empty:
            return 0
        self.ticks = df if self.ticks is None else pd.concat([self.ticks, df], ignore_index=True)
        self.last_msc = int(self.ticks["time_msc"].max())
        return len(df)

    def snap_book(self, now):
        if not self.book_on:
            return
        b = mt5.market_book_get(self.symbol)
        if not b:
            return
        bids = sorted((x for x in b if x.type in (mt5.BOOK_TYPE_BUY, mt5.BOOK_TYPE_BUY_MARKET)), key=lambda x: -x.price)[:NIVEIS_BOOK]
        asks = sorted((x for x in b if x.type in (mt5.BOOK_TYPE_SELL, mt5.BOOK_TYPE_SELL_MARKET)), key=lambda x: x.price)[:NIVEIS_BOOK]
        self.book = ([[x.price, x.volume_dbl] for x in bids], [[x.price, x.volume_dbl] for x in asks])
        row = {"t": now.timestamp()}
        for side, lv in (("bid", bids), ("ask", asks)):
            for k in range(NIVEIS_BOOK):
                row[f"{side}_p{k}"] = lv[k].price if k < len(lv) else np.nan
                row[f"{side}_v{k}"] = lv[k].volume_dbl if k < len(lv) else np.nan
        self.book_rows.append(row)

    def publish(self, now):
        """Retrato ao vivo para o painel. Le os negocios por conta propria (o arquivo do dia so e gravado
        a cada SALVAR_A_CADA) e nunca mexe no que vai para o disco."""
        start = datetime.fromtimestamp(self.live_msc / 1000, tz=timezone.utc) if self.live_msc else now.replace(hour=0, minute=0, second=0, microsecond=0)
        r = mt5.copy_ticks_range(self.symbol, start, now + timedelta(minutes=1), mt5.COPY_TICKS_TRADE)
        if r is not None and len(r):
            msc, price, vol = r["time_msc"].astype(np.int64), r["last"], r["volume_real"]
            flags = np.asarray(r["flags"]).astype(np.int64)
            agr = np.where(flags & mt5.TICK_FLAG_BUY, 1, np.where(flags & mt5.TICK_FLAG_SELL, -1, 0))
            new = msc > self.live_msc
            if new.any():
                self.saldo_dia += float((agr[new] * vol[new]).sum())
                if self.abertura is None:
                    self.abertura = float(price[new][0])
                self._somar_perfil(price[new], vol[new], agr[new])
                self.recent += [[int(m), float(p), float(v), int(a)] for m, p, v, a in zip(msc[new], price[new], vol[new], agr[new])]
                self.live_msc = int(msc[new].max())
        corte = self.live_msc - JANELA_MS
        self.recent = [x for x in self.recent if x[0] >= corte]
        def saldo(ms):
            lim = self.live_msc - ms
            return sum(x[2] * x[3] for x in self.recent if x[0] >= lim)
        compra = sum(x[2] for x in self.recent if x[3] > 0)
        venda = sum(x[2] for x in self.recent if x[3] < 0)
        dados = {"t": time.time(), "simbolo": self.symbol, "ultimo": self.recent[-1][1] if self.recent else None,
                 "bids": self.book[0], "asks": self.book[1], "fita": self.recent[-FITA:],
                 "saldo_dia": self.saldo_dia, "saldo_1m": saldo(60_000), "saldo_5m": saldo(JANELA_MS),
                 "compra_5m": compra, "venda_5m": venda, "abertura": self.abertura,
                 "perfil": [[p, *v] for p, v in sorted(self.perfil.items())]}
        VIVO.mkdir(parents=True, exist_ok=True)
        tmp = VIVO / f"{self.prefix}.json.tmp"
        tmp.write_text(json.dumps(dados), encoding="utf-8")
        try:
            os.replace(tmp, VIVO / f"{self.prefix}.json")
        except PermissionError:  # o painel estava lendo o arquivo: fica pro proximo segundo
            pass

    def flush(self):
        if self.day is None:
            return
        tf, bf = self._day_files(self.day)
        if self.ticks is not None and len(self.ticks):
            write(tf, self.ticks)
        if self.book_rows:
            new = pd.DataFrame(self.book_rows)
            old = pd.read_parquet(bf) if bf.exists() else None
            write(bf, new if old is None else pd.concat([old, new]))
            self.book_rows = []


def main():
    connect()
    ativos = [Ativo(p) for p in PREFIXES]
    last_save, last_contract = 0.0, 0.0
    log(f"gravando {', '.join(PREFIXES)} em {OUT.relative_to(ROOT)}")
    while True:
        try:
            if time.time() - last_contract > 600:
                for a in ativos:
                    a.refresh_contract()
                last_contract = time.time()
            for a in ativos:
                now = a.server_now()
                if now is None:
                    continue
                day = now.date().isoformat()
                if day != a.day:
                    a.start_day(day)
                if ABERTURA <= (now.hour, now.minute) <= FECHAMENTO:
                    a.snap_book(now)
                    if a.prefix == AO_VIVO:
                        a.publish(now)
            if time.time() - last_save > SALVAR_A_CADA:
                for a in ativos:
                    now = a.server_now()
                    if now is None or a.day is None:
                        continue
                    n = a.pull_ticks(now)
                    a.flush()
                    if n:
                        log(f"{a.prefix}: +{n} ticks (dia {a.day}: {len(a.ticks)})")
                last_save = time.time()
            time.sleep(1)
        except KeyboardInterrupt:
            for a in ativos:
                a.flush()
            log("parado")
            return
        except Exception as e:  # MT5 caiu ou reiniciou: reconecta e segue
            log(f"erro: {e!r}, reconectando")
            mt5.shutdown()
            time.sleep(10)
            connect()
            for a in ativos:
                a.symbol = None
            last_contract = 0.0


if __name__ == "__main__":
    main()
