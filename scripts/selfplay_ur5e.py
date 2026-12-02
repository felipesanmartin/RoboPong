#!/usr/bin/env python3
"""Self-play training for two-arm air hockey (envs/selfplay_env.py).

Arm A is the PPO learner; arm B is drawn each point from a pool of the learner's past
snapshots (plus the hand-written blocker). Every --snapshot_every steps the learner is
added to the pool, so its opponents keep getting stronger.

Progress is measured against fixed opponents that never change: the blocker and the
starting model. A rising win rate against them means real improvement, not just
beating the latest snapshot. best_model.zip is the snapshot with the best average
win-minus-loss rate against them.

Usage (from RoboPong/):
    python3 scripts/selfplay_ur5e.py --init saved_models/ur5e_ppo_goal_wide/best_model/best_model.zip \\
        --timesteps 10000000
    # watch: python3 scripts/run_ur5e.py --env two_arm_goal \\
    #     --model_path saved_models/ur5e_selfplay/best_model/best_model.zip --opponent <other model>
"""

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

_project_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
sys.path.insert(0, os.path.join(_project_root, "scripts"))

from envs.selfplay_env import SelfPlayEnv
from train_ur5e import EpisodeStatsCallback, graft_weights, reward_params_for

MONITOR_KEYS = ("win", "loss", "opp_classical")


def play_match(policy, env: SelfPlayEnv, points: int, seed: int) -> dict:
    """Learner (deterministic) vs env's fixed opponent; serves alternate."""
    wins = losses = 0
    for p in range(points):
        obs, _ = env.reset(seed=seed + p, options={"receiver": p % 2})
        done = False
        while not done:
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        wins += info["win"]
        losses += info["loss"]
    return {"win": wins / points, "loss": losses / points}


class SelfPlayCallback(BaseCallback):
    """Add the learner to the opponent pool and benchmark it against fixed opponents."""

    def __init__(self, pool_dir, best_dir, benchmarks, snapshot_every, eval_points, history_path):
        super().__init__()
        self.pool_dir, self.best_dir = pool_dir, best_dir
        self.benchmarks = benchmarks  # name -> SelfPlayEnv with a fixed opponent
        self.snapshot_every, self.eval_points = snapshot_every, eval_points
        self.history_path = history_path
        self.next_snapshot = snapshot_every
        self.best_score = -np.inf
        self.history = []

    def _on_training_start(self) -> None:
        self.next_snapshot = self.num_timesteps + self.snapshot_every
        self._benchmark()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_snapshot:
            self.next_snapshot += self.snapshot_every
            self.model.save(os.path.join(self.pool_dir, f"gen_{self.num_timesteps:010d}.zip"))
            self._benchmark()
        return True

    def _benchmark(self) -> None:
        row = {"steps": int(self.num_timesteps)}
        for name, env in self.benchmarks.items():
            r = play_match(self.model.policy, env, self.eval_points, seed=90_000)
            row[name] = r
            self.logger.record(f"benchmark/win_vs_{name}", r["win"])
            self.logger.record(f"benchmark/loss_vs_{name}", r["loss"])
        score = float(np.mean([r["win"] - r["loss"] for k, r in row.items() if k != "steps"]))
        row["score"] = score
        self.history.append(row)
        with open(self.history_path, "w") as f:
            json.dump(self.history, f, indent=1)
        text = "  ".join(f"vs {k}: {r['win']:.0%} won / {r['loss']:.0%} lost"
                         for k, r in row.items() if isinstance(r, dict))
        best = score > self.best_score
        if best:
            self.best_score = score
            self.model.save(os.path.join(self.best_dir, "best_model.zip"))
        print(f"[benchmark] {self.num_timesteps:,} steps  {text}  score {score:+.2f}"
              f"{'  (new best)' if best else ''}", flush=True)


def main(args):
    cfg = {}
    cfg_path = os.path.join(_project_root, "configs", "ppo_config.yaml")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}
    ppo_cfg = cfg.get("ppo", {})
    reward_params = reward_params_for(cfg, "goal")

    save_dir = args.save_dir
    pool_dir = os.path.join(save_dir, "pool")
    best_dir = os.path.join(save_dir, "best_model")
    log_dir = os.path.join(save_dir, "logs")
    for d in (pool_dir, best_dir, log_dir, os.path.join(save_dir, "checkpoints")):
        os.makedirs(d, exist_ok=True)

    # The starting model is the first opponent in the pool
    if not os.listdir(pool_dir):
        shutil.copy(args.init, os.path.join(pool_dir, "gen_0000000000.zip"))

    env_kwargs = dict(
        opponent="pool", pool_dir=pool_dir, latest_prob=args.latest_prob,
        classical_prob=args.classical_prob, reward_params=reward_params,
    )
    print("=" * 68)
    print("Two-arm air hockey self-play (PPO)")
    print(f"Start model:   {args.init}")
    print(f"Timesteps:     {args.timesteps:,} on {args.num_envs} envs")
    print(f"Pool:          {pool_dir} (snapshot every {args.snapshot_every:,} steps)")
    print(f"Opponents:     newest {args.latest_prob:.0%}, blocker {args.classical_prob:.0%}, older rest")
    print("=" * 68)

    vec_env = make_vec_env(
        SelfPlayEnv, n_envs=args.num_envs, seed=args.seed, env_kwargs=env_kwargs,
        vec_env_cls=SubprocVecEnv, vec_env_kwargs=dict(start_method="fork"),
    )
    vec_env = VecMonitor(vec_env, filename=os.path.join(log_dir, "train_monitor.csv"), info_keywords=MONITOR_KEYS)

    benchmarks = {
        "blocker": SelfPlayEnv(opponent="classical", reward_params=reward_params),
        "start": SelfPlayEnv(opponent=args.init, opponent_deterministic=True, reward_params=reward_params),
    }

    if args.resume:
        model = PPO.load(args.resume, env=vec_env, device="cpu")
    else:
        model = PPO(
            "MlpPolicy", vec_env,
            learning_rate=args.lr if args.lr else ppo_cfg.get("learning_rate", 3e-4),
            n_steps=ppo_cfg.get("n_steps", 2048), batch_size=ppo_cfg.get("batch_size", 128),
            n_epochs=ppo_cfg.get("n_epochs", 10), gamma=ppo_cfg.get("gamma", 0.99),
            gae_lambda=ppo_cfg.get("gae_lambda", 0.95), clip_range=ppo_cfg.get("clip_range", 0.2),
            ent_coef=ppo_cfg.get("ent_coef", 0.005), target_kl=ppo_cfg.get("target_kl"),
            policy_kwargs=dict(net_arch=ppo_cfg.get("net_arch", dict(pi=[256, 256], vf=[256, 256]))),
            verbose=1, seed=args.seed, device="cpu",
        )
        graft_weights(model, args.init)

    callbacks = [
        SelfPlayCallback(pool_dir, best_dir, benchmarks, args.snapshot_every, args.eval_points,
                         os.path.join(log_dir, "benchmarks.json")),
        CheckpointCallback(save_freq=max(500_000 // args.num_envs, 1), save_path=os.path.join(save_dir, "checkpoints"),
                           name_prefix="selfplay"),
        EpisodeStatsCallback(MONITOR_KEYS),
    ]
    t0, steps0 = time.time(), model.num_timesteps
    model.learn(total_timesteps=args.timesteps, callback=callbacks, reset_num_timesteps=not args.resume)
    model.save(os.path.join(save_dir, "ppo_ur5e_final.zip"))
    elapsed = time.time() - t0
    print("=" * 68)
    print(f"Done in {elapsed / 60:.1f} min ({(model.num_timesteps - steps0) / elapsed:.0f} steps/s)")
    print(f"Final: {os.path.join(save_dir, 'ppo_ur5e_final.zip')}")
    print(f"Best:  {os.path.join(best_dir, 'best_model.zip')}  (benchmark history: {log_dir}/benchmarks.json)")
    vec_env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Two-arm air hockey self-play")
    p.add_argument("--init", default="saved_models/ur5e_ppo_goal_wide/best_model/best_model.zip",
                   help="26-input goal model to start from (also the 'start' benchmark opponent)")
    p.add_argument("--resume", default="", help="Continue a self-play run from this model")
    p.add_argument("--timesteps", type=int, default=10_000_000)
    p.add_argument("--num_envs", type=int, default=8)
    p.add_argument("--snapshot_every", type=int, default=500_000, help="Steps between pool snapshots and benchmarks")
    p.add_argument("--eval_points", type=int, default=40, help="Points per benchmark match")
    p.add_argument("--latest_prob", type=float, default=0.5)
    p.add_argument("--classical_prob", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--save_dir", default="saved_models/ur5e_selfplay")
    main(p.parse_args())
