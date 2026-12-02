"""Self-play wrapper: arm A learns, arm B is a frozen opponent.

Wraps TwoArmGoalUR5eEnv (one point per episode) as a single-arm env, so PPO trains an
ordinary 26-input, 2-output goal policy that drops into run_ur5e.py and GoalUR5eEnv.

Opponents for arm B:
  * "pool": at every reset, pick from the snapshots in pool_dir (past versions of the
    learner, saved by scripts/selfplay_ur5e.py): the newest with probability latest_prob,
    the hand-written blocker with probability classical_prob, otherwise a random snapshot.
    Mixing old and new opponents keeps the learner from forgetting how to beat old styles.
  * "classical": the blocker, which tracks the predicted arrival of the puck at its paddle
    line (classical_two_arm_controller.py's rule, sent as a velocity command).
  * a path to a .zip model: always that model.

Reward: arm A's goal reward (+goal, -conceded, strike bonus, aim shaping), so beating the
opponent is what pays. info adds win/loss (1 or 0) and the opponent's name.
"""

import glob
import os
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from controllers.classical_ur5e_controller import predict_intercept_y
from envs.goal_ur5e_env import GoalUR5eEnv
from envs.two_arm_goal_env import TwoArmGoalUR5eEnv

_OBS_SPACE = None


def goal_observation_space() -> spaces.Box:
    """The single-arm goal env's observation space (bounds the policies were trained with)."""
    global _OBS_SPACE
    if _OBS_SPACE is None:
        env = GoalUR5eEnv()
        _OBS_SPACE = env.observation_space
        env.close()
    return _OBS_SPACE


def classical_action(env, arm) -> np.ndarray:
    """The classical blocker as a velocity command for one arm of a two-arm env.

    Moves the paddle to where the puck will cross its paddle line (side-wall bounces
    included), as in controllers/classical_two_arm_controller.py, as fast as the arm's
    velocity limits allow. It shoots only by meeting the puck, it never aims.
    """
    px, py, pvx, pvy = env.puck_local(arm)
    ty = predict_intercept_y(px, py, pvx, pvy, paddle_x=env.base_xe, side_walls=True)
    vx = (env.base_xe - arm.target[0]) / (env.max_vel_x * env.dt_ctrl)
    vy = (ty - arm.target[1]) / (env.max_vel_y * env.dt_ctrl)
    return np.clip([vx, vy], -1.0, 1.0)


class SelfPlayEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(
        self,
        opponent: str = "pool",
        pool_dir: str = "",
        latest_prob: float = 0.5,
        classical_prob: float = 0.15,
        opponent_deterministic: bool = False,
        max_cached: int = 12,
        render_mode: Optional[str] = None,
        **env_kwargs,
    ):
        torch.set_num_threads(1)  # many of these run in parallel workers
        self.env = TwoArmGoalUR5eEnv(render_mode=render_mode, **env_kwargs)
        self.render_mode = render_mode
        self.observation_space = goal_observation_space()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.opponent, self.pool_dir = opponent, pool_dir
        self.latest_prob, self.classical_prob = latest_prob, classical_prob
        self.opponent_deterministic = opponent_deterministic
        self.max_cached = max_cached
        self._cache: Dict[str, Any] = {}
        self._opp_policy = None
        self.opponent_name = ""

    # --- opponents ---------------------------------------------------------------
    def _load(self, path: str):
        if path not in self._cache:
            from stable_baselines3 import PPO

            if len(self._cache) >= self.max_cached:
                self._cache.pop(next(iter(self._cache)))
            self._cache[path] = PPO.load(path, device="cpu").policy
        return self._cache[path]

    def _pick_opponent(self) -> None:
        if self.opponent == "classical":
            choice = "classical"
        elif self.opponent != "pool":
            choice = self.opponent
        else:
            files = sorted(glob.glob(os.path.join(self.pool_dir, "*.zip")))
            r = self.np_random.random()
            if not files or r < self.classical_prob:
                choice = "classical"
            elif r < self.classical_prob + self.latest_prob:
                choice = files[-1]
            else:
                choice = files[self.np_random.integers(len(files))]
        self._opp_policy = None if choice == "classical" else self._load(choice)
        self.opponent_name = os.path.basename(choice)

    def _arm_obs(self, i: int) -> np.ndarray:
        obs = self.env.local_obs(self.env.arms[i]).astype(np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _opponent_action(self) -> np.ndarray:
        if self._opp_policy is None:
            return classical_action(self.env, self.env.arms[1])
        action, _ = self._opp_policy.predict(self._arm_obs(1), deterministic=self.opponent_deterministic)
        return action

    # --- gym API -----------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        self._pick_opponent()
        _, info = self.env.reset(seed=seed, options=options)
        info["opponent"] = self.opponent_name
        return self._arm_obs(0), info

    def step(self, action: np.ndarray):
        both = np.concatenate([np.asarray(action, dtype=np.float64).reshape(2), self._opponent_action()])
        _, reward, terminated, truncated, info = self.env.step(both)
        info["win"] = int(info["winner"] == "a")
        info["loss"] = int(info["winner"] == "b")
        info["opp_classical"] = int(self._opp_policy is None)
        info["opponent"] = self.opponent_name
        return self._arm_obs(0), reward, terminated, truncated, info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()
