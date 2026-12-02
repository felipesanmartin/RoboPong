"""Labelled example-episode videos for each controller (seed-42 models, episode seed 1000)."""
import os
import sys

import cv2
import mujoco
import numpy as np
from stable_baselines3 import PPO

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from controllers.classical_two_arm_controller import VideoWriter
from envs.base_ur5e_env import HitCounter
from envs.hockey_ur5e_env import HockeyUR5eEnv
from envs.two_arm_ur5e_env import TwoArmHockeyUR5eEnv
from evaluate import LINE_X, SHARED, SINGLE, classical_targets

OUT = os.path.join(ROOT, "figures", "videos")
W, H = 1280, 720
SEED = 1000


def renderer_for(env, camera):
    env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, W)
    env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, H)
    r = mujoco.Renderer(env.model, H, W)
    if camera == "free":
        # Same framing as the two-arm world's side_view camera
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.0, 0.0, 0.0]
        camera.distance, camera.azimuth, camera.elevation = 4.77, 90.0, -33.0
    return lambda: (r.update_scene(env.data, camera=camera), r.render())[1]


def overlay(frame, title, hits, t):
    frame = frame.copy()
    cv2.rectangle(frame, (0, 0), (W, 64), (20, 24, 30), -1)
    cv2.putText(frame, title, (24, 42), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    stats = f"Hits: {hits}   Time: {t:4.1f} s"
    (tw, _), _ = cv2.getTextSize(stats, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
    cv2.putText(frame, stats, (W - tw - 24, 42), cv2.FONT_HERSHEY_DUPLEX, 0.9, (220, 224, 230), 2, cv2.LINE_AA)
    return frame


def record(name, title, env, kind, model=None, camera="side_view", test_frame=False):
    obs, _ = env.reset(seed=SEED)
    render = renderer_for(env, camera)
    if test_frame:
        cv2.imwrite(f"{OUT}/{name}_test.png", cv2.cvtColor(overlay(render(), title, 0, 0.0), cv2.COLOR_RGB2BGR))
        return
    writer = VideoWriter(f"{OUT}/{name}.mp4", W, H, 50)
    counters = [HitCounter(min_gap=0.18, rising_edge=False) for _ in env.arms]
    cur = [np.array([env.base_xe, 0.0]) for _ in env.arms]
    two_arm = isinstance(env, TwoArmHockeyUR5eEnv)
    writer.write(overlay(render(), title, 0, 0.0))
    done, steps = False, 0
    while not done:
        if kind == "classical":
            targets = classical_targets(env, cur)
            if two_arm:
                obs, _, te, tr, _ = env.step_targets(targets)
            else:
                arm = env.arms[0]
                arm.target = np.array([targets[0][0], targets[0][1], env.z_plane])
                arm.drive(env.kin, env.data)
                env.simulate()
                x, y, _, _ = env.get_puck_state(ground_truth=True)
                te, tr = x < LINE_X or abs(y) > 0.95, steps + 1 >= env.max_episode_steps
        elif kind == "independent":
            lo, hi = model.observation_space.low, model.observation_space.high
            a = np.concatenate([model.predict(np.clip(env.local_obs(arm), lo, hi), deterministic=True)[0] for arm in env.arms])
            obs, _, te, tr, _ = env.step(a)
        else:
            obs, _, te, tr, _ = env.step(model.predict(obs, deterministic=True)[0])
        steps += 1
        done = te or tr
        for arm, c in zip(env.arms, counters):
            c.update(arm.contact, env.data.time, valid=arm.to_local(*env.get_puck_state(ground_truth=True))[2] > 0.3)
        writer.write(overlay(render(), title, sum(c.count for c in counters), steps * env.dt_ctrl))
    # Hold the last frame for a second so a lost puck is visible
    last = overlay(render(), title + ("  - puck lost" if te else ""), sum(c.count for c in counters), steps * env.dt_ctrl)
    for _ in range(50):
        writer.write(last)
    writer.close()
    print(f"{name}: {steps} steps, {'lost puck' if te else 'kept in play'}, hits {sum(c.count for c in counters)}", flush=True)


if __name__ == "__main__":
    test = len(sys.argv) > 1 and sys.argv[1] == "test"
    single = HockeyUR5eEnv()
    record("single_arm_classical", "Single arm - classical controller", single, "classical", camera="free", test_frame=test)
    if test:
        sys.exit()
    record("single_arm_ppo_rebound", "Single arm - PPO (rebound reward)", single, "ppo", PPO.load(SINGLE["rebound"], device="cpu"), camera="free")
    two = TwoArmHockeyUR5eEnv()
    record("two_arm_classical", "Two arms - classical controller", two, "classical")
    record("two_arm_ppo_individual_sparse", "Two arms - PPO, individual rewards (sparse)", two, "independent", PPO.load(SINGLE["sparse"], device="cpu"))
    record("two_arm_ppo_shared_rebound", "Two arms - PPO, shared reward (rebound)", two, "ppo", PPO.load(SHARED["rebound"], device="cpu"))
