#!/usr/bin/env python3
"""Record a two-arm air hockey match to mp4, with a scoreboard.

Arm A (left, defends the blue goal) runs --model_path; arm B (right, defends the orange
goal) runs --opponent: another model, or 'classical' for the classical blocker.
Serves alternate between the arms, as in run_ur5e.py.

Usage (from RoboPong/):
    python3 scripts/record_match.py --model_path saved_models/ur5e_selfplay/best_model/best_model.zip \\
        --opponent classical --points 8 --out videos/selfplay_vs_classical.mp4
"""

import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import numpy as np
from stable_baselines3 import PPO

_project_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, _project_root)

from controllers.classical_two_arm_controller import VideoWriter
from envs.two_arm_goal_env import TwoArmGoalUR5eEnv
from scripts.run_ur5e import make_policy

WHITE, BLUE, ORANGE = (255, 255, 255), (60, 130, 240), (240, 130, 40)  # RGB


def draw_scoreboard(frame, names, score, point, n_points, message=""):
    h, w = frame.shape[:2]
    frame = frame.copy()
    cv2.rectangle(frame, (0, 0), (w, 70), (20, 22, 28), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, f"{names[0]}  {score[0]}", (30, 47), font, 1.1, BLUE, 2, cv2.LINE_AA)
    right = f"{score[1]}  {names[1]}"
    (tw, _), _ = cv2.getTextSize(right, font, 1.1, 2)
    cv2.putText(frame, right, (w - tw - 30, 47), font, 1.1, ORANGE, 2, cv2.LINE_AA)
    mid = message or f"point {point}/{n_points}"
    (tw, _), _ = cv2.getTextSize(mid, font, 0.9, 2)
    cv2.putText(frame, mid, ((w - tw) // 2, 45), font, 0.9, WHITE, 2, cv2.LINE_AA)
    return frame


def main(args):
    env = TwoArmGoalUR5eEnv(render_mode="rgb_array", render_camera=args.camera)
    model = PPO.load(args.model_path, device="cpu")
    opponent = "classical" if args.opponent == "classical" else PPO.load(args.opponent, device="cpu")
    policy = make_policy(model, env, deterministic=True, opponent=opponent)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    h, w = env.render_size
    fps = int(round(1.0 / env.dt_ctrl))
    writer = VideoWriter(args.out, w, h, fps)
    names = [args.name_a, args.name_b]
    score = [0, 0]
    draws = 0
    for p in range(args.points):
        obs, _ = env.reset(seed=args.seed_start + p, options={"receiver": p % 2})
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
            writer.write(draw_scoreboard(env.render(), names, score, p + 1, args.points))
        if info["winner"] == "a":
            score[0] += 1
            msg = f"GOAL {names[0]}"
        elif info["winner"] == "b":
            score[1] += 1
            msg = f"GOAL {names[1]}"
        else:
            draws += 1
            msg = "no score"
        # Hold the last frame for a second with the result
        last = draw_scoreboard(env.render(), names, score, p + 1, args.points, msg)
        for _ in range(fps):
            writer.write(last)
        print(f"point {p + 1}: {msg}  ({score[0]}-{score[1]}, {draws} draws)", flush=True)
    writer.close()
    env.close()
    print(f"Saved {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Record a two-arm air hockey match")
    p.add_argument("--model_path", default="saved_models/ur5e_selfplay/best_model/best_model.zip")
    p.add_argument("--opponent", default="classical", help="Model .zip for arm B, or 'classical'")
    p.add_argument("--name_a", default="PPO (self-play)")
    p.add_argument("--name_b", default="Classical")
    p.add_argument("--points", type=int, default=8)
    p.add_argument("--seed_start", type=int, default=20000)
    p.add_argument("--camera", default="side_view", help="side_view or top_down")
    p.add_argument("--out", default="videos/selfplay_vs_classical.mp4")
    main(p.parse_args())
