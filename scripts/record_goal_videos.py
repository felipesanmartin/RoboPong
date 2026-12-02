#!/usr/bin/env python3
"""Film the classical controller and a trained policy shooting at the goal (single arm).

Both controllers face the same serves (same seeds), one shot per episode as in the goal
task. Writes one mp4 per controller plus a side-by-side mp4. A bar along the top shows the
controller, the elapsed time and the goals scored so far; the result of each shot is
shown for half a second at its end.

The classical controller is the rule from controllers/classical_ur5e_controller.py: move
the paddle to where the puck will cross the paddle line (side-wall bounces included). It
doesn't aim. It is sent through the same velocity commands and limits as the policy.

Usage (from RoboPong/):
    python3 scripts/record_goal_videos.py --shots 20
    python3 scripts/record_goal_videos.py --model saved_models/ur5e_ppo_goal_wide/best_model/best_model.zip
"""

import argparse
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

_project_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from controllers.classical_ur5e_controller import predict_intercept_y
from envs.goal_ur5e_env import GoalUR5eEnv

from PIL import Image, ImageDraw, ImageFont

W, H, BAR = 960, 540, 44
HOLD = 25  # frames to show each shot's result (0.5 s at 50 fps)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19)
RESULT_TEXT = {"goal": "GOAL", "miss": "MISS", "conceded": "CONCEDED", "timeout": "NO SHOT"}
RESULT_COLOR = {"goal": (90, 220, 110), "miss": (255, 110, 100), "conceded": (255, 110, 100),
                "timeout": (200, 200, 200)}


def classical_policy(env):
    def act(_obs):
        arm = env.arms[0]
        px, py, pvx, pvy = env.get_puck_state(ground_truth=True)
        ty = predict_intercept_y(px, py, pvx, pvy, paddle_x=env.base_xe, side_walls=True)
        vx = (env.base_xe - arm.target[0]) / (env.max_vel_x * env.dt_ctrl)
        vy = (ty - arm.target[1]) / (env.max_vel_y * env.dt_ctrl)
        return np.clip([vx, vy], -1.0, 1.0)
    return act


def trained_policy(path):
    from stable_baselines3 import PPO
    model = PPO.load(path, device="cpu")
    n = model.observation_space.shape[0]
    return lambda obs: model.predict(obs[:n], deterministic=True)[0]


def overlay(frame, name, t, goals, shots, result=None):
    """Translucent dark bar over the top of the frame: title left, goals and time right;
    the result of a shot in the middle while it is held."""
    img = Image.fromarray(frame).convert("RGBA")
    bar = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(bar).rectangle([0, 0, W, BAR], fill=(15, 15, 20, 200))
    img = Image.alpha_composite(img, bar).convert("RGB")
    d = ImageDraw.Draw(img)
    y = BAR // 2
    d.text((14, y), name, font=FONT, fill="white", anchor="lm")
    d.text((W - 14, y), f"Goals: {goals}/{shots}   Time: {t:.1f} s", font=FONT, fill="white", anchor="rm")
    if result:
        d.text((W * 0.62, y), RESULT_TEXT[result], font=FONT, fill=RESULT_COLOR[result], anchor="mm")
    return np.asarray(img)[:, :, ::-1].copy()  # RGB -> BGR for ffmpeg


def record(name, make_policy, shots, seed_start):
    """Frames (BGR) of `shots` one-shot episodes, and the number of goals."""
    env = GoalUR5eEnv()
    env.model.vis.global_.offwidth, env.model.vis.global_.offheight = W, H
    renderer = mujoco.Renderer(env.model, H, W)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 5.4, 90.0, -32.0
    cam.lookat[:] = [0.1, 0.0, -0.25]
    policy = make_policy(env)

    frames, goals, t = [], 0, 0.0
    for shot in range(shots):
        obs, _ = env.reset(seed=seed_start + shot)
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
            t += env.dt_ctrl
            renderer.update_scene(env.data, cam)
            frame = renderer.render()
            if done:
                goals += info["outcome"] == "goal"
                for _ in range(HOLD):
                    frames.append(overlay(frame, name, t, goals, shot + 1, info["outcome"]))
            else:
                frames.append(overlay(frame, name, t, goals, shot))
    renderer.close()
    env.close()
    return frames, goals


def write_mp4(path, frames, fps):
    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "22", path],
        stdin=subprocess.PIPE,
    )
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    fps = int(round(1.0 / GoalUR5eEnv().dt_ctrl))
    runs = [("Single arm - Classical controller", lambda env: classical_policy(env), "classical"),
            ("Single arm - PPO (goal reward)", lambda env: trained_policy(args.model), "trained")]
    all_frames = []
    for name, make, tag in runs:
        frames, goals = record(name, make, args.shots, args.seed_start)
        path = os.path.join(args.out_dir, f"goal_{tag}.mp4")
        write_mp4(path, frames, fps)
        print(f"{name}: {goals}/{args.shots} goals -> {path}")
        all_frames.append(frames)

    # Side by side; the shorter video holds its last frame
    n = max(len(f) for f in all_frames)
    gap = np.full((H, 8, 3), 255, dtype=np.uint8)
    both = [np.hstack([all_frames[0][min(i, len(all_frames[0]) - 1)], gap,
                       all_frames[1][min(i, len(all_frames[1]) - 1)]]) for i in range(n)]
    path = os.path.join(args.out_dir, "goal_classical_vs_trained.mp4")
    write_mp4(path, both, fps)
    print(f"Side by side -> {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Film classical vs trained controller on the goal task")
    p.add_argument("--model", default="saved_models/ur5e_ppo_goal_wide/best_model/best_model.zip")
    p.add_argument("--shots", type=int, default=20)
    p.add_argument("--seed_start", type=int, default=1000)
    p.add_argument("--out_dir", default="videos/goal_game")
    main(p.parse_args())
