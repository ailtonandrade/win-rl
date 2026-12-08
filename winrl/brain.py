"""Raio-x real da rede de um trader durante o estudo, para o telao do escritorio.

A cada atualizacao do PPO grava brain.json na pasta do trader com:
- arquitetura, numero de parametros e tamanho dos arquivos (o tamanho NAO muda ao aprender: so os valores dos pesos);
- as ligacoes mais fortes de cada camada da rede que decide (peso real, com sinal);
- ativacoes de cada neuronio para candles que o trader acabou de estudar (passados de verdade pela rede);
- quanto cada camada mudou desde a atualizacao anterior e as metricas de treino do PPO.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from .features import FEATURE_SETS, POSITION_FEATURES

TOP_EDGES = (700, 900, 384)  # entrada->oculta1, oculta1->oculta2, oculta2->acoes
N_SAMPLES = 8
HIST = 240
METRICS = {"train/entropy_loss": "entropia", "train/approx_kl": "kl", "train/explained_variance": "var_explicada",
           "train/value_loss": "erro_valor", "train/policy_gradient_loss": "grad_politica", "train/clip_fraction": "clip"}


def _layers(policy):
    lin = [m for m in policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    return lin + [policy.action_net]


def _top_edges(w: np.ndarray, k: int):
    flat = np.abs(w).ravel()
    k = min(k, flat.size)
    idx = np.argpartition(flat, -k)[-k:]
    out_i, in_i = np.unravel_index(idx, w.shape)
    return [[int(a), int(b), round(float(w[b, a]), 4)] for a, b in zip(in_i, out_i)]


class BrainCallback(BaseCallback):
    def __init__(self, trader_dir: Path, name: str, round_: int, feature_set: str, files: dict):
        super().__init__()
        self.path = trader_dir / "brain.json"
        self.name, self.round, self.files = name, round_, files
        self.inputs = list(FEATURE_SETS[feature_set]) + POSITION_FEATURES
        self.prev = None
        self.obs = None
        self.hist = []
        if self.path.exists():  # continua a curva das rodadas anteriores
            try:
                self.hist = json.loads(self.path.read_text())["hist"][-HIST:]
            except (ValueError, KeyError):
                self.hist = []

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        # buffer cheio com o que ele acabou de viver. No rollout_start o SB3 ja zerou o buffer,
        # por isso os candles sao guardados aqui e passam pela rede depois do treino.
        buf = self.model.rollout_buffer.observations
        rows = buf.reshape(-1, buf.shape[-1])
        self.obs = rows[np.linspace(0, len(rows) - 1, N_SAMPLES).astype(int)].copy()

    def _on_rollout_start(self):
        # roda logo depois de cada train() do PPO: os pesos acabaram de mudar
        if self.model.num_timesteps == 0 or self.obs is None:
            return
        try:
            self._write()
        except Exception as e:  # o raio-x nunca pode derrubar o estudo
            print("brain:", e)

    def _write(self):
        pol = self.model.policy
        layers = _layers(pol)
        ws = [l.weight.detach().cpu().numpy() for l in layers]
        change = [None] * len(ws)
        if self.prev is not None:
            change = [round(float(np.linalg.norm(w - p) / max(np.linalg.norm(p), 1e-9)), 6) for w, p in zip(ws, self.prev)]
        self.prev = [w.copy() for w in ws]

        x = torch.as_tensor(self.obs, dtype=torch.float32)
        acts = [x.numpy()]
        with torch.no_grad():
            h = x
            for l in layers[:-1]:
                h = torch.tanh(l(h))
                acts.append(h.numpy())
            probs = torch.softmax(layers[-1](h), dim=-1).numpy()
        samples = [{"layers": [np.round(a[s].astype(float), 3).tolist() for a in acts], "probs": np.round(probs[s].astype(float), 3).tolist()}
                   for s in range(N_SAMPLES)]

        lv = self.model.logger.name_to_value
        eps = [e["r"] for e in self.model.ep_info_buffer] if self.model.ep_info_buffer else []
        point = {"t": self.model.num_timesteps, "round": self.round,
                 "pts_dia": round(float(np.mean(eps)) / self.model.get_env().get_attr("reward_scale")[0], 1) if eps else None,
                 "mudanca": change, **{v: (round(float(lv[k]), 5) if k in lv else None) for k, v in METRICS.items()}}
        self.hist = (self.hist + [point])[-HIST:]

        n_params = sum(p.numel() for p in pol.parameters())
        sizes = {k: (os.path.getsize(p) if Path(p).exists() else None) for k, p in self.files.items()}
        out = {"name": self.name, "round": self.round, "time": time.time(), "steps": self.model.num_timesteps,
               "arch": [ws[0].shape[1]] + [w.shape[0] for w in ws], "inputs": self.inputs,
               "outputs": ["zerar", "comprar", "vender"], "params": int(n_params),
               "params_politica": int(sum(l.weight.numel() + l.bias.numel() for l in layers)),
               "neuronios": int(ws[0].shape[1] + 2 * sum(w.shape[0] for w in ws[:-1]) + ws[-1].shape[0] + 1),
               "bytes_pesos": int(n_params * 4), "arquivos": sizes,
               "edges": [_top_edges(w, k) for w, k in zip(ws, TOP_EDGES)],
               "peso_max": [round(float(np.abs(w).max()), 4) for w in ws],
               "samples": samples, "hist": self.hist}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, separators=(",", ":")))
        for _ in range(20):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:
                time.sleep(.05)
