"""Servidor do escritorio/painel, num processo proprio que nao cai quando uma rodada termina.

O run.py sobe este servidor na primeira vez e depois so aponta qual pasta de dados ele deve mostrar
(dashboard/ativo_<porta>.txt), entao trocar de time entre rodadas nao derruba a pagina.
Uso: python scripts/painel.py PORTA [HOST]
"""
import functools
import http.server
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASH = ROOT / "dashboard"


def pointer(port: int) -> Path:
    return DASH / f"ativo_{port}.txt"


def data_dir(port: int) -> Path:
    try:
        name = pointer(port).read_text(encoding="utf-8").strip()
    except OSError:
        name = "data"
    return DASH / Path(name).name


class Quiet(http.server.SimpleHTTPRequestHandler):
    port = 0

    def do_GET(self):
        if self.path.split("?", 1)[0] in ("", "/"):  # a raiz vai direto para o escritorio
            self.send_response(302)
            self.send_header("Location", "/escritorio.html")
            self.end_headers()
            return
        super().do_GET()

    def translate_path(self, path):
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/data/"):
            return str(data_dir(self.port) / clean[len("/data/"):])
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1])
    host = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"  # 0.0.0.0 = outros aparelhos da rede local
    Quiet.port = port
    srv = http.server.ThreadingHTTPServer((host, port), functools.partial(Quiet, directory=str(DASH)))
    print(f"painel em {host}:{port}, dados em {data_dir(port).name}", flush=True)
    srv.serve_forever()
