"""Uma rodada de estudo de UM trader do time (o run.py roda os 5 em paralelo).

1. o aprendiz (learner.zip) continua estudando ate PASSOS_POR_RODADA nos pregoes de treino,
   com uma taxa de aprendizado propria de cada trader (diversidade);
   a cada RESET_APRENDIZ_APOS rodadas sem promocao, antes recomeca (rede nova ou copia do campeao);
   com AVALIAR_A_CADA, faz provas curtas no caminho e guarda o melhor ponto: parar antes de decorar;
2. prova: aprendiz e campeao jogam os pregoes de validacao (que nenhum dos dois estudou).
   A validacao e sorteada em janelas a cada rodada: metade para a parada, metade para a promocao;
3. promocao por merito: compara o resultado DIA A DIA (teste t pareado). So promove se o
   aprendiz for melhor na media e com t >= PROMOCAO_T_MIN. Senao o campeao fica.

  python scripts/team_round.py --trader 0 --round 3
"""
import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402

from winrl.env import WinDayTradeEnv, big_loss_charge  # noqa: E402
from stable_baselines3.common.utils import get_schedule_fn  # noqa: E402

from winrl.brain import BrainCallback  # noqa: E402
from winrl.team import Trader, load_settings, probs_fn, splits  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--trader", type=int, required=True)
p.add_argument("--round", type=int, required=True)
p.add_argument("--steps", type=int, help="sobrescreve PASSOS_POR_RODADA")
p.add_argument("--ini", default=str(ROOT / "megazord.ini"))
a = p.parse_args()

torch.set_num_threads(1)
s = load_settings(Path(a.ini))
tr = Trader(a.trader, s.team_dir, s.nomes_desde)
tr.dir.mkdir(parents=True, exist_ok=True)
steps = a.steps or s.passos_por_rodada


def progress(**kw):
    (tr.dir / "progress.json").write_text(json.dumps({"round": a.round, "name": tr.name, "steps_total": steps,
                                                      "time": time.time(), **kw}))


class Progress(BaseCallback):
    def __init__(self):
        super().__init__()
        self.start = None

    def _on_step(self):
        if self.start is None:
            self.start = self.num_timesteps
        if self.n_calls % 500 == 0:
            progress(phase="estudando", steps_done=self.num_timesteps - self.start, total_timesteps=self.num_timesteps)
        return True


LR_BASE = 3e-4
LR_MULT = [1.0, .7, .5, .35, .25]  # cada trader estuda num ritmo diferente

train_df, val_df, _ = splits(s)
hist = tr.history
fails = 0
for r in reversed(hist):
    if r.get("promoted"):
        break
    fails += 1
reset = bool(s.reset_aprendiz_apos) and fails > 0 and fails % s.reset_aprendiz_apos == 0 and tr.champion.exists()
fresh = reset and s.reset_do_zero
if reset and not fresh:
    # travado: o aprendiz recomeca do melhor cerebro ja testado e refina com passos menores
    shutil.copy(tr.champion, tr.learner)
lr = LR_BASE * LR_MULT[a.trader % len(LR_MULT)] * (.5 if reset and not fresh else 1.0)

venv = make_vec_env(lambda: WinDayTradeEnv(train_df, s.env), n_envs=4, seed=a.trader * 1000 + a.round)
if tr.learner.exists() and not fresh:
    model = PPO.load(tr.learner, env=venv, device="cpu")
    model.learning_rate = lr
    model.lr_schedule = get_schedule_fn(lr)
else:
    model = PPO("MlpPolicy", venv, seed=a.trader * 7919 + a.round if fresh else a.trader, n_steps=2048, batch_size=1024, learning_rate=lr, gamma=0.99,
                gae_lambda=0.95, ent_coef=0.01, clip_range=0.2, policy_kwargs=dict(net_arch=s.rede), device="cpu")
if reset and not fresh:
    model.set_random_seed(a.trader * 7919 + a.round)

# ---------------------------------------------------------------- validacao sorteada da rodada
def val_env(days):
    env = WinDayTradeEnv(val_df, s.env, random_days=False)  # features no df inteiro: sem aquecimento quebrado
    env.days = [d for d in env.days if d[0] in days]
    return env


val_days = [d for d, _, _ in WinDayTradeEnv(val_df, s.env, random_days=False).days]
stopping = s.avaliar_a_cada > 0
if stopping:
    # mesmo sorteio para os 5 traders da rodada; janelas de pregoes seguidos guardam o regime de cada trecho
    blocks = [val_days[i:i + s.bloco_validacao] for i in range(0, len(val_days), s.bloco_validacao)]
    order = np.random.default_rng(a.round).permutation(len(blocks))
    half = len(blocks) // 2
    stop_days = {d for i in order[:half] for d in blocks[i]}
    stop_env = val_env(stop_days)
    val = val_env(set(val_days) - stop_days)
else:
    val = val_env(set(val_days))
all_days = [d for d, _, _ in val.days]


def score(policy_or_path, env=None):
    """Resultado na validacao: total e a nota de cada pregao (para comparar dia a dia).

    A nota do dia e o PnL menos a mesma cobranca de perdas grandes do aprendizado, para a promocao
    premiar o que o treino pede: lucro sem caudas."""
    env = env or val
    days = [d for d, _, _ in env.days]
    pol = PPO.load(policy_or_path, device="cpu") if isinstance(policy_or_path, Path) else policy_or_path
    f = probs_fn(pol)
    r = env.run_policy(lambda o: int(np.argmax(f(o))))
    df = r.frame()
    if len(df):
        df["nota"] = df["pts"] - df["pts"].map(lambda p: big_loss_charge(p, s.env))
    daily = df.groupby("day")["nota"].sum() if len(df) else pd.Series(dtype=float)
    daily = np.array([float(daily.get(d, 0.0)) for d in days])
    pts = float(df["pts"].sum()) if len(df) else 0.0
    return {"pts": round(pts, 1), "nota": round(float(daily.sum()), 1), "trades": len(df), "pts_dia": round(pts / len(days), 1),
            "acerto": round(float((df["pts"] > 0).mean()), 3) if len(df) else None}, daily


# ---------------------------------------------------------------- estudo com parada no melhor ponto
progress(phase="estudando", steps_done=0, total_timesteps=model.num_timesteps)
brain = BrainCallback(tr.dir, tr.name, a.round, s.features, {"aprendiz": tr.learner, "campeao": tr.champion})
callbacks = [Progress(), brain]
start_ts = model.num_timesteps
checks = []
if not stopping:
    model.learn(total_timesteps=steps, callback=callbacks, reset_num_timesteps=False, progress_bar=False)
else:
    best_nota, best_state, best_at, stale = None, None, 0, 0
    def check(done):
        r = score(model, stop_env)[0]
        ok = r["trades"] >= s.min_trades_dia * len(stop_env.days)  # quem quase nao opera nao vira melhor ponto
        checks.append({"passos": done, "nota": r["nota"], "trades": r["trades"], "valido": ok})
        return r["nota"] if ok else None

    if not fresh and tr.learner.exists():  # o ponto de partida tambem concorre: estudar mais pode piorar
        best_nota = check(0)
        if best_nota is not None:
            best_state = copy.deepcopy(model.policy.state_dict())
    done = 0
    while done < steps and stale < s.paciencia:
        chunk = min(s.avaliar_a_cada, steps - done)
        model.learn(total_timesteps=chunk, callback=callbacks, reset_num_timesteps=False, progress_bar=False)
        done = model.num_timesteps - start_ts
        nota = check(done)
        if nota is None:
            stale = 0 if best_nota is None else stale + 1  # sem ponto valido ainda: continua estudando
        elif best_nota is None or nota > best_nota:
            best_nota, best_state, best_at, stale = nota, copy.deepcopy(model.policy.state_dict()), done, 0
        else:
            stale += 1
        progress(phase="estudando", steps_done=done, total_timesteps=model.num_timesteps, melhor_passos=best_at)
    if best_state is not None:
        model.policy.load_state_dict(best_state)
model.save(tr.learner)

progress(phase="prova", steps_done=steps, total_timesteps=model.num_timesteps)
learner, l_daily = score(tr.learner)
if tr.champion.exists():
    champion, c_daily = score(tr.champion)
    diff = l_daily - c_daily
    sd = diff.std(ddof=1) if len(diff) > 1 else 0.0
    t_stat = float(diff.mean() / (sd / np.sqrt(len(diff)))) if sd > 0 else 0.0
    # a nota pune perdas grandes: sem exigir lucro real, ficar parado (nota 0) ganharia de um campeao arriscado
    active = learner["trades"] >= s.min_trades_dia * len(all_days)
    promoted = bool(diff.mean() > 0 and t_stat >= s.promocao_t_min and learner["pts"] > 0 and active)
else:
    champion, diff, t_stat, promoted = None, np.zeros(len(all_days)), None, True
if promoted:
    shutil.copy(tr.learner, tr.champion)
    versions = tr.dir / "versions"
    versions.mkdir(exist_ok=True)
    shutil.copy(tr.learner, versions / f"champion_round_{a.round}.zip")

row = {"round": a.round, "time": time.strftime("%Y-%m-%d %H:%M"), "total_timesteps": model.num_timesteps,
       "learner": learner, "champion_before": champion, "promoted": promoted,
       "t_stat": None if t_stat is None else round(t_stat, 2),
       "diff_pts_dia": round(float(diff.mean()), 1), "dias_melhor": int((diff > 0).sum()), "dias_pior": int((diff < 0).sum()),
       "lr": lr, "reset": reset, "do_zero": fresh, "parada": checks,
       "val_days": len(all_days), "val_period": f"{val_df['time'].min():%Y-%m-%d} a {val_df['time'].max():%Y-%m-%d}"}
tr.append_history(row)
progress(phase="pronto", steps_done=steps, total_timesteps=model.num_timesteps, learner=learner,
         champion=learner if promoted else champion, promoted=promoted, t_stat=row["t_stat"], reset=reset)
print(json.dumps(row))
