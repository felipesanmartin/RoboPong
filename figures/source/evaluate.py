"""Evaluate controllers on interception rate, survival and hits (seed-42 models, 100 episodes)."""
import json
import os
import sys

import numpy as np
from stable_baselines3 import PPO

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
from controllers.classical_ur5e_controller import predict_intercept_y
from envs.base_ur5e_env import HitCounter
from envs.hockey_ur5e_env import HockeyUR5eEnv
from envs.two_arm_ur5e_env import TwoArmHockeyUR5eEnv

REACH_X = -1.2  # measured forward reach limit of the paddle, local frame
LINE_X = -1.95  # puck is lost once it passes this, local frame
SEEDS = range(1000, 1100)
M = f"{ROOT}/saved_models"
SINGLE = {"rebound": f"{M}/ur5e_ppo/ppo_ur5e_final.zip", "sparse": f"{M}/ur5e_ppo_sparse/ppo_ur5e_final.zip",
          "dense": f"{M}/ur5e_ppo_dense/ppo_ur5e_final.zip"}
SHARED = {r: f"{M}/ur5e_ppo_two_arm_{r}/ppo_ur5e_final.zip" for r in SINGLE}


def classical_targets(env, cur):
    """The existing classical controller's intercept prediction and smoothing, per arm."""
    out = []
    for arm, c in zip(env.arms, cur):
        px, py, pvx, pvy = arm.to_local(*env.get_puck_state(ground_truth=True))
        ty = predict_intercept_y(px, py, pvx, pvy, paddle_x=env.base_xe, side_walls=True)
        c[0] += float(np.clip(env.base_xe - c[0], -0.08, 0.08))
        c[1] += float(np.clip(ty - c[1], -0.12, 0.12))
        out.append(c.copy())
    return out


def run(env, kind, model=None, episodes=SEEDS):
    two_arm = isinstance(env, TwoArmHockeyUR5eEnv)
    trials = intercepted = survived = 0
    hits = []
    for seed in episodes:
        obs, _ = env.reset(seed=seed)
        counters = [HitCounter(min_gap=0.18, rising_edge=False) for _ in env.arms]
        active = [False] * len(env.arms)
        prev_x = [arm.to_local(*env.get_puck_state(ground_truth=True))[0] for arm in env.arms]
        cur = [np.array([env.base_xe, 0.0]) for _ in env.arms]
        done = terminated = False
        steps = 0
        while not done:
            if kind == "classical":
                targets = classical_targets(env, cur)
                if two_arm:
                    obs, _, terminated, truncated, _ = env.step_targets(targets)
                else:  # the single-arm env has no target interface, so drive the arm directly
                    arm = env.arms[0]
                    arm.target = np.array([targets[0][0], targets[0][1], env.z_plane])
                    arm.drive(env.kin, env.data)
                    env.simulate()
                    x, y, _, _ = env.get_puck_state(ground_truth=True)
                    terminated = x < LINE_X or abs(y) > 0.95
                    truncated = steps + 1 >= env.max_episode_steps
            elif kind == "independent":
                lo, hi = model.observation_space.low, model.observation_space.high
                a = np.concatenate([model.predict(np.clip(env.local_obs(arm), lo, hi), deterministic=True)[0] for arm in env.arms])
                obs, _, terminated, truncated, _ = env.step(a)
            else:
                obs, _, terminated, truncated, _ = env.step(model.predict(obs, deterministic=True)[0])
            steps += 1
            done = terminated or truncated

            for i, arm in enumerate(env.arms):
                x, y, vx, vy = arm.to_local(*env.get_puck_state(ground_truth=True))
                counters[i].update(arm.contact, env.data.time, valid=vx > 0.3)
                # A trial is any puck heading at the arm inside its reach, including one a touch didn't stop
                if not active[i] and x <= REACH_X and vx < 0 and not arm.contact:
                    active[i] = True
                    trials += 1
                if active[i] and arm.contact:
                    intercepted += 1
                    active[i] = False
                elif active[i] and (x < LINE_X or terminated or x > REACH_X):
                    active[i] = False  # missed: passed the paddle or left the zone untouched
                prev_x[i] = x
        if truncated and not terminated:
            # Trials still open at the time limit had no outcome, so drop them
            trials -= sum(active)
            survived += 1
        hits.append(sum(c.count for c in counters))
    n = len(episodes)
    return {"trials": trials, "intercepted": intercepted, "interception_rate": intercepted / max(trials, 1),
            "episodes": n, "survived": survived, "survival_rate": survived / n,
            "hits_mean": float(np.mean(hits)), "hits_se": float(np.std(hits) / np.sqrt(n))}


if __name__ == "__main__":
    which = sys.argv[1]
    results = {}
    if which == "single":
        env = HockeyUR5eEnv()
        results["classical"] = run(env, "classical")
        for r, p in SINGLE.items():
            results[f"ppo_{r}"] = run(env, "ppo", PPO.load(p, device="cpu"))
    elif which == "two_arm_classical":
        results["classical"] = run(TwoArmHockeyUR5eEnv(), "classical")
    elif which == "two_arm_independent":
        env = TwoArmHockeyUR5eEnv()
        for r, p in SINGLE.items():
            results[f"independent_{r}"] = run(env, "independent", PPO.load(p, device="cpu"))
    elif which == "two_arm_shared":
        env = TwoArmHockeyUR5eEnv()
        for r, p in SHARED.items():
            results[f"shared_{r}"] = run(env, "ppo", PPO.load(p, device="cpu"))
    for k, v in results.items():
        print(f"{k:22s} intercept {v['interception_rate']:.1%} ({v['intercepted']}/{v['trials']}) | "
              f"survive {v['survival_rate']:.0%} | hits {v['hits_mean']:.2f} ± {v['hits_se']:.2f}", flush=True)
    json.dump(results, open(sys.argv[2], "w"), indent=1)
