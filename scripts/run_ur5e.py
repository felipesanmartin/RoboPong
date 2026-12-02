#!/usr/bin/env python3
"""Run and Visualize Trained UR5e PPO Policy in MuJoCo Interactive Viewer.

Usage (from RoboPong/ directory):
    python3 scripts/run_ur5e.py
    python3 scripts/run_ur5e.py --use_camera
    python3 scripts/run_ur5e.py --model_path saved_models/ur5e_ppo/best_model/best_model.zip
    python3 scripts/run_ur5e.py --headless --episodes 5
    python3 scripts/run_ur5e.py --headless --episodes 100 --modes gt camera \\
        --models rebound=saved_models/ur5e_ppo/ppo_ur5e_final.zip \\
                 sparse=saved_models/ur5e_ppo_sparse/ppo_ur5e_final.zip
    python3 scripts/run_ur5e.py --env two_arm --reward sparse
    python3 scripts/run_ur5e.py --env two_arm --reward sparse --independent
    python3 scripts/run_ur5e.py --env goal
    python3 scripts/run_ur5e.py --env two_arm_goal --episodes 20
    python3 scripts/run_ur5e.py --env two_arm_goal --model_path goal.zip --opponent rebound.zip
    python3 scripts/run_ur5e.py --env two_arm_goal --model_path goal.zip --opponent classical
"""

import argparse
import os
import sys
import time

import numpy as np
from stable_baselines3 import PPO

# Ensure project root is on python import path
_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.abspath(os.path.join(_current_dir, ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from envs.two_arm_ur5e_env import TwoArmHockeyUR5eEnv
from envs.hockey_ur5e_env import HockeyUR5eEnv
from envs.goal_ur5e_env import GoalUR5eEnv
from envs.two_arm_goal_env import TwoArmGoalUR5eEnv
from envs.selfplay_env import classical_action
from envs.rewards import REWARD_TYPES
from scripts.train_ur5e import default_model_dir, load_config, reward_params_for


def find_default_model(reward_type: str = "rebound", env_type: str = "single") -> str:
    """Locate the best or final trained UR5e PPO model for the given reward and env."""
    model_dir = default_model_dir(reward_type, env_type)
    for path in [
        os.path.join(model_dir, "best_model", "best_model.zip"),
        os.path.join(model_dir, "ppo_ur5e_final.zip"),
    ]:
        if os.path.exists(path):
            return path
    return ""


def make_policy(model, env, deterministic: bool, opponent=None):
    """Return obs -> action for env, running single-arm policies on each arm of the two-arm env.

    opponent: optional second single-arm model for arm B, or "classical" for the classical
    blocker (default: the same model on both arms).
    """
    # A model with fewer inputs than the env provides gets the first ones: goal envs append
    # extra entries (predicted arrival) after the classic 23-dim observation
    n_in = model.observation_space.shape[0]
    single_arm = n_in in (23, 26)  # classic, or with predicted arrival
    if isinstance(env, TwoArmHockeyUR5eEnv) and single_arm:
        arm_models = [model, opponent or model]

        def act(obs):
            # Each arm sees only its own observation, clipped like in single-arm training
            return np.concatenate([
                classical_action(env, arm) if isinstance(m, str) else m.predict(
                    np.clip(env.local_obs(arm)[: m.observation_space.shape[0]],
                            m.observation_space.low, m.observation_space.high),
                    deterministic=deterministic,
                )[0]
                for m, arm in zip(arm_models, env.arms)
            ])

        return act
    return lambda obs: model.predict(obs[:n_in], deterministic=deterministic)[0]


def run_episodes(policy, env, args: argparse.Namespace, verbose: bool) -> dict:
    """Run seeded episodes and collect per-episode results.

    Args:
        policy: Function mapping an observation to an action.
        env: HockeyUR5eEnv to run in.
        args: Parsed command-line arguments.
        verbose: Print a line per episode.

    Returns:
        Dictionary of per-episode reward, length, rebounds and wall hits lists.
    """
    results = {"rewards": [], "lengths": [], "rebounds": [], "wall_hits": [], "goals": [], "conceded": [], "winners": []}
    match = isinstance(env, TwoArmGoalUR5eEnv)
    dt = env.dt_ctrl

    for ep in range(1, args.episodes + 1):
        # Same seeds for every model so they all face the same pucks
        # In a two-arm match the serve alternates between the arms
        options = {"receiver": (ep - 1) % 2} if match else None
        obs, info = env.reset(seed=args.seed_start + ep - 1, options=options)
        ep_reward = 0.0
        step_count = 0
        done = False

        while not done:
            t_start = time.time()

            action = policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            step_count += 1
            done = terminated or truncated

            if not args.headless and env.viewer is not None:
                if not env.viewer.is_running():
                    done = True
                    break
                elapsed = time.time() - t_start
                if dt - elapsed > 0:
                    time.sleep(dt - elapsed)

        results["rewards"].append(ep_reward)
        results["lengths"].append(step_count)
        results["rebounds"].append(info.get("rebounds", 0))
        results["wall_hits"].append(info.get("wall_hits", 0))
        results["goals"].append(info.get("goals", 0))
        results["conceded"].append(info.get("conceded", 0))
        results["winners"].append(info.get("winner"))

        if verbose and match:
            print(
                f"Point {ep:3d} | {str(info.get('outcome')).upper():7s} | "
                f"Strikes A/B: {info.get('strikes_a', 0):2d}/{info.get('strikes_b', 0):2d} | Steps: {step_count:4d}"
            )
        elif verbose and isinstance(env, GoalUR5eEnv):
            print(
                f"Episode {ep:2d} | {str(info.get('outcome')).upper():8s} | "
                f"Reward: {ep_reward:6.1f} | Strikes: {info.get('rebounds', 0):2d} | "
                f"Post/wall hits: {info.get('wall_hits', 0):2d} | Steps: {step_count:3d}"
            )
        elif verbose:
            status = f"SURVIVED ({env.max_episode_steps} STEPS)" if step_count >= env.max_episode_steps else "MISSED / OUT"
            hit_label = "Paddle hits" if isinstance(env, TwoArmHockeyUR5eEnv) else "Wall hits"
            print(
                f"Episode {ep:2d} | Status: {status:21s} | "
                f"Reward: {ep_reward:7.1f} | Rebounds: {info.get('rebounds', 0):2d} | "
                f"{hit_label}: {info.get('wall_hits', 0):2d} | "
                f"Steps: {step_count:3d}"
            )

        if not args.headless and env.viewer is not None and not env.viewer.is_running():
            break

    return results


def print_summary(results: dict, max_steps: int, hit_label: str = "Wall Hits", goal_task: bool = False,
                  match: bool = False):
    """Print the summary block for one model and puck sensor."""
    n = max(1, len(results["rewards"]))
    if match:
        w = results["winners"]
        a, b = w.count("a"), w.count("b")
        print("=" * 68)
        print("Match Summary (arm A = model, arm B = opponent):")
        print(f"Points played:      {len(w)}")
        print(f"Arm A won:          {a} ({a / n:.0%})")
        print(f"Arm B won:          {b} ({b / n:.0%})")
        print(f"No score:           {n - a - b} (draw at {max_steps} steps or puck off the table)")
        print(f"Strikes per point:  {sum(results['rebounds']) / n:.1f}")
        print(f"Mean point length:  {np.mean(results['lengths']):.0f} steps ({np.mean(results['lengths']) * 0.02:.1f} s)")
        print("=" * 68)
        return
    if goal_task:
        goals, conceded = sum(results["goals"]), sum(results["conceded"])
        print("=" * 68)
        print("Evaluation Results Summary:")
        print(f"Episodes Completed: {len(results['rewards'])}")
        print(f"Mean Episode Reward: {np.mean(results['rewards']):.1f} +/- {np.std(results['rewards']):.1f}")
        print(f"Goals scored:       {goals}/{n} ({goals / n:.0%})")
        print(f"Goals conceded:     {conceded}/{n} ({conceded / n:.0%})")
        print(f"Missed / timeout:   {n - goals - conceded}/{n}")
        print(f"Strikes per episode: {sum(results['rebounds']) / n:.1f}")
        print(f"Mean Episode Length: {np.mean(results['lengths']):.1f} steps")
        print("=" * 68)
        return
    total_rebounds = sum(results["rebounds"])
    total_wall_hits = sum(results["wall_hits"])
    survived = sum(l >= max_steps for l in results["lengths"])
    print("=" * 68)
    print("Evaluation Results Summary:")
    print(f"Episodes Completed: {len(results['rewards'])}")
    print(f"Mean Episode Reward: {np.mean(results['rewards']):.1f} +/- {np.std(results['rewards']):.1f}")
    print(f"Total Rebounds:     {total_rebounds} ({total_rebounds / n:.1f} per episode)")
    print(f"Total {hit_label + ':':14s}{total_wall_hits} ({total_wall_hits / n:.1f} per episode)")
    print(f"Survival Rate:      {survived}/{len(results['lengths'])} ({survived / n:.0%})")
    print(f"Mean Episode Length: {np.mean(results['lengths']):.1f} steps")
    print("=" * 68)


def main(args: argparse.Namespace):
    """Evaluate and visualize trained UR5e air hockey policies.

    Args:
        args: Parsed command-line arguments specifying evaluation settings.
    """
    side_walls = args.side_walls.lower() in ("true", "1", "yes")
    reward_params = reward_params_for(load_config(args.config), args.reward)

    if args.models:
        models = dict(spec.split("=", 1) for spec in args.models)
    elif args.env == "two_arm_goal":
        models = {"goal": args.model_path or find_default_model("goal", "goal")}
    elif args.independent:
        models = {f"{args.reward}_independent": args.model_path or find_default_model(args.reward)}
    else:
        models = {args.reward: args.model_path or find_default_model(args.reward, args.env)}
    goal_task = args.env == "goal"
    match = args.env == "two_arm_goal"
    opponent = None
    if match and args.opponent == "classical":
        opponent = "classical"
    elif match and args.opponent:
        if not os.path.exists(args.opponent):
            print(f"Error: opponent model not found at '{args.opponent}'")
            sys.exit(1)
        opponent = PPO.load(args.opponent, device="cpu")
    for name, path in models.items():
        if not path or not os.path.exists(path):
            print(f"Error: Trained UR5e model '{name}' not found at '{path}'!")
            print("Please train a model first using train_ur5e.py or specify --model_path.")
            sys.exit(1)

    modes = args.modes or (["camera"] if args.use_camera else ["gt"])
    if args.env in ("two_arm", "two_arm_goal") and "camera" in modes:
        print("Error: the two-arm env only supports ground-truth puck state (--modes gt).")
        sys.exit(1)
    verbose = len(models) == 1 and len(modes) == 1

    print("=" * 68)
    print("Evaluating Trained 6-DOF UR5e Hockey Rebound Policy")
    for name, path in models.items():
        print(f"Model:       {path}" if verbose else f"Model:       {name} = {path}")
    print(f"Side Walls:  {'ENABLED (rebound bank shots)' if side_walls else 'DISABLED (open court)'}")
    print(f"Puck Sensor: {', '.join('BIRD-EYE CAMERA (Color Detector)' if m == 'camera' else 'Ground Truth State' for m in modes)}")
    print(f"Environment: {args.env}")
    print(f"Reward:      {args.reward}")
    print(f"Episodes:    {args.episodes} (seeds {args.seed_start}-{args.seed_start + args.episodes - 1})")
    print(f"Rendering:   {'Headless' if args.headless else 'Interactive MuJoCo GUI (50 FPS) + Camera Feed'}")
    print("=" * 68)

    results = {}
    for mode in modes:
        if match:
            env = TwoArmGoalUR5eEnv(
                render_mode=None if args.headless else "human",
                reward_type=args.reward,
                reward_params=reward_params,
                show_camera=not args.headless,
            )
        elif args.env == "two_arm":
            env = TwoArmHockeyUR5eEnv(
                render_mode=None if args.headless else "human",
                reward_type=args.reward,
                reward_params=reward_params,
                show_camera=not args.headless,
            )
        elif goal_task:
            env = GoalUR5eEnv(
                render_mode=None if args.headless else "human",
                use_camera=(mode == "camera"),
                show_camera=not args.headless,
                reward_type=args.reward,
                reward_params=reward_params,
            )
        else:
            env = HockeyUR5eEnv(
                render_mode=None if args.headless else "human",
                side_walls=side_walls,
                use_camera=(mode == "camera"),
                show_camera=not args.headless,
                reward_type=args.reward,
                reward_params=reward_params,
            )
        hit_label = "Paddle Hits" if args.env == "two_arm" else "Wall Hits"
        try:
            for name, path in models.items():
                # Small policy, so CPU keeps the GPU free for other work
                try:
                    model = PPO.load(path, device="cpu")
                except ModuleNotFoundError:
                    # Old venv (Python 3.8 / NumPy 1.x) can't unpickle fields of
                    # models saved with NumPy 2.x. Evaluation doesn't need them,
                    # so supply stand-ins. Prefer .venv311 (requirements-two-arm.txt).
                    compat = {
                        "observation_space": env.observation_space,
                        "action_space": env.action_space,
                        "lr_schedule": lambda _: 0.0,
                        "clip_range": lambda _: 0.2,
                        "_last_obs": None,
                        "_last_episode_starts": None,
                        "ep_info_buffer": None,
                        "ep_success_buffer": None,
                        "rollout_buffer_class": None,
                    }
                    model = PPO.load(path, device="cpu", custom_objects=compat)
                if match and model.observation_space.shape[0] not in (23, 26):
                    print(f"Error: two_arm_goal plays single-arm (23- or 26-input) models; '{path}' has "
                          f"{model.observation_space.shape[0]} inputs.")
                    sys.exit(1)
                policy = make_policy(model, env, args.deterministic, opponent)
                results[(name, mode)] = run_episodes(policy, env, args, verbose)
                if verbose:
                    print_summary(results[(name, mode)], env.max_episode_steps, hit_label, goal_task, match)
                else:
                    print(f"[{mode}] {name} done", flush=True)
        except KeyboardInterrupt:
            print("\nEvaluation interrupted by user.")
            break
        finally:
            max_steps = env.max_episode_steps
            env.close()

    # Wall hits are mean ± standard error over episodes; for the goal task, goal and concede rates
    col_a, col_b = ("A win %", "B win %") if match else ("goal %", "concede %") if goal_task else ("hits", "survive")
    header = f"{'policy':24s}" + "".join(
        f" | {mode.upper() + ' ' + col_a:>13s} {mode.upper() + ' ' + col_b:>14s}" for mode in modes
    )
    print("\n" + header + "\n" + "-" * len(header))
    for name in models:
        line = f"{name:24s}"
        for mode in modes:
            r = results.get((name, mode))
            if not r or not r["lengths"]:
                line += f" | {'-':>13s} {'-':>14s}"
                continue
            if match:
                line += f" | {r['winners'].count('a') / len(r['winners']):13.0%} {r['winners'].count('b') / len(r['winners']):14.0%}"
                continue
            if goal_task:
                line += f" | {np.mean(r['goals']):13.0%} {np.mean(r['conceded']):14.0%}"
                continue
            hits = np.array(r["wall_hits"], dtype=float)
            survive = np.mean([l >= max_steps for l in r["lengths"]])
            line += f" | {hits.mean():6.2f} ± {hits.std() / np.sqrt(len(hits)):4.2f} {survive:14.0%}"
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate & Visualize Trained UR5e Air Hockey PPO Policy"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="",
        help="Path to trained .zip model (default: searches saved_models/ur5e_ppo/)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[],
        help="Evaluate several models as name=path.zip entries (overrides --model_path)",
    )
    parser.add_argument(
        "--env",
        type=str,
        choices=["single", "two_arm", "goal", "two_arm_goal"],
        default="single",
        help="single-arm rebound, two-arm, single-arm goal-scoring, or two-arm air hockey match "
        "(default: single)",
    )
    parser.add_argument(
        "--opponent",
        type=str,
        default="",
        help="two_arm_goal: single-arm model for arm B, or 'classical' for the classical blocker (default: same model as arm A)",
    )
    parser.add_argument(
        "--independent",
        action="store_true",
        help="In the two-arm env, run the single-arm model for --reward on each arm",
    )
    parser.add_argument(
        "--reward",
        type=str,
        choices=REWARD_TYPES,
        default=None,
        help="Reward the policy was trained with; picks default model dir and reward printout "
        "(default: goal for --env goal, else rebound)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="YAML config to read reward params from (default: configs/ppo_config.yaml)",
    )
    parser.add_argument(
        "--side_walls",
        type=str,
        default="true",
        help="Include lateral side rebound walls (true/false, default: true)",
    )
    parser.add_argument(
        "--use_camera",
        action="store_true",
        default=False,
        help="Estimate puck state from bird's-eye camera color detector instead of simulator state",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["gt", "camera"],
        default=None,
        help="Puck sensors to evaluate with, e.g. '--modes gt camera' (overrides --use_camera)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of episodes to run (default: 10)",
    )
    parser.add_argument(
        "--seed_start",
        type=int,
        default=1000,
        help="Seed of the first episode, kept separate from training seeds (default: 1000)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without GUI rendering",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=True,
        help="Use deterministic actions (default: True)",
    )
    parsed_args = parser.parse_args()
    if parsed_args.reward is None:
        parsed_args.reward = "goal" if parsed_args.env in ("goal", "two_arm_goal") else "rebound"
    main(parsed_args)
