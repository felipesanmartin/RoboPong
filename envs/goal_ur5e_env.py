"""Air hockey goal-scoring task for the single UR5e arm.

Same robot and action (2 dims) as HockeyUR5eEnv. The observation is the 23-dim rebound
observation plus, with arrival_obs (default), the predicted arrival of the puck at the
paddle line: [y, vy, time] after side-wall bounces (26 dims). Aiming needs the paddle
within ~1.5 cm of the right spot, which is hard to infer from raw puck state. The far wall (x = +2.0 m) has a 0.80 m goal opening
(models/ur5e/back_with_goal.xml); the robot's own end (x < -1.95 m) is open, as in the
rebound task. The goal is always in the same place relative to the robot, so the
observation does not need to include it.

An episode ends when the robot scores, concedes (puck past the robot or off the table),
misses (with end_on_miss, the puck hits the far wall beside the goal), or after
max_episode_steps. end_on_miss gives one shot per episode, as against an opponent who
would take the puck after a miss; without it a missed shot comes back for another try.
"""

import os
from typing import Any, Dict, Optional, Tuple

import mujoco
import numpy as np
from gymnasium import spaces

from envs.base_ur5e_env import ARRIVAL_TTI_MAX
from envs.hockey_ur5e_env import HockeyUR5eEnv

# Bounds of the appended [arrival y, arrival vy, arrival time]
ARRIVAL_LOW = np.array([-1.0, -20.0, 0.0], dtype=np.float32)
ARRIVAL_HIGH = np.array([1.0, 20.0, ARRIVAL_TTI_MAX], dtype=np.float32)

_project_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
GOAL_MODEL = os.path.join(_project_root, "models", "ur5e", "hockey_ur5e_goal_world.xml")

GOAL_HALF_WIDTH = 0.40  # opening is |y| < 0.40 m, 0.80 m wide (back_with_goal.xml; was 0.25)
GOAL_X = 2.0            # puck centre past the wall's mid-plane can only have come through the opening
CONCEDE_X = -1.95


class GoalUR5eEnv(HockeyUR5eEnv):
    """UR5e air hockey: shoot the puck into the goal in the far wall."""

    def __init__(
        self,
        use_camera: bool = False,
        show_camera: bool = False,
        frame_skip: int = 20,
        max_episode_steps: int = 500,
        render_mode: Optional[str] = None,
        reward_type: str = "goal",
        reward_params: Optional[Dict[str, Any]] = None,
        puck_speed: Tuple[float, float] = (1.0, 4.8),
        end_on_miss: bool = True,
        goal_half_width: float = GOAL_HALF_WIDTH,
        arrival_obs: bool = True,
        **kwargs,
    ):
        kwargs.pop("side_walls", None)  # the goal scene always has side walls
        super().__init__(
            model_path=GOAL_MODEL,
            side_walls=True,
            use_camera=use_camera,
            show_camera=show_camera,
            frame_skip=frame_skip,
            max_episode_steps=max_episode_steps,
            render_mode=render_mode,
            reward_type=reward_type,
            reward_params=reward_params,
            **kwargs,
        )
        # Slower pucks than the rebound task leave time to line up an aimed shot
        self.puck_speed = puck_speed
        self.end_on_miss = end_on_miss
        self.goal_half_width = goal_half_width
        self.arrival_obs = arrival_obs
        if arrival_obs:
            self.observation_space = spaces.Box(
                low=np.concatenate([self.observation_space.low, ARRIVAL_LOW]),
                high=np.concatenate([self.observation_space.high, ARRIVAL_HIGH]),
                dtype=np.float32,
            )
        # Frame the whole table so the goal is in view
        self.viewer_distance, self.viewer_lookat = 5.0, [0.0, 0.0, 0.0]
        self.goals = 0
        self.conceded = 0

    def set_goal_half_width(self, half_width: float) -> None:
        """Curriculum: count far-wall hits within |y| < half_width as goals (min: the real GOAL_HALF_WIDTH)."""
        self.goal_half_width = max(GOAL_HALF_WIDTH, float(half_width))

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super(HockeyUR5eEnv, self).reset(seed=seed)
        self.step_count = 0
        self.goals = 0
        self.conceded = 0
        self.rebound_counter.reset()
        self.wall_hit_counter.reset()
        self.reset_robot_ready()

        # Every puck starts in the far half heading toward the robot, so any goal
        # needs a strike (side walls only flip vy; only the paddle can reverse vx)
        x = self.np_random.uniform(0.0, 1.5)
        y = self.np_random.uniform(-0.6, 0.6)
        vx = -self.np_random.uniform(*self.puck_speed)
        vy = self.np_random.uniform(-1.0, 1.0)
        q, v = self.puck_qpos, self.puck_dof
        self.data.qpos[q : q + 3] = [x + 0.5, y, 0.0]  # puck joints are relative to x = -0.5
        self.data.qvel[v : v + 3] = [vx, vy, 0.0]
        mujoco.mj_forward(self.model, self.data)
        self.prev_puck_vx = vx

        obs = self._get_obs()
        self.reward_fn.reset(self._get_obs(ground_truth=True) if self.use_camera else obs)
        return obs, {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        contact = self.apply_action(action)

        obs = self._get_obs()
        # Reward and termination use the true puck state, even when the policy sees the camera estimate
        gt_obs = self._get_obs(ground_truth=True) if self.use_camera else obs
        puck_x, puck_y, puck_vx = float(gt_obs[4]), float(gt_obs[5]), float(gt_obs[6])

        hit = self.rebound_counter.update(contact, self.data.time, valid=puck_vx > 0.3)
        wall_hit = self.wall_hit_counter.update(self.wall_contact_detected, self.data.time)

        # A wider curriculum goal also counts post hits within |y| < goal_half_width
        scored = (puck_x > GOAL_X and abs(puck_y) < GOAL_HALF_WIDTH) or (
            self.goal_half_width > GOAL_HALF_WIDTH and wall_hit and abs(puck_y) < self.goal_half_width
        )
        conceded = not scored and (puck_x < CONCEDE_X or abs(puck_y) > 0.95)
        missed = self.end_on_miss and wall_hit and not scored
        self.goals += int(scored)
        self.conceded += int(conceded)
        terminated = scored or conceded or missed
        truncated = self.step_count >= self.max_episode_steps

        reward = self.reward_fn.compute(
            obs=gt_obs,
            action=action,
            info={
                "goal_scored": scored,
                "conceded": conceded,
                "contact_detected": hit,
                "wall_hit": wall_hit,
                "terminated": terminated,
            },
        )
        self.prev_puck_vx = puck_vx

        outcome = (
            "goal" if scored else "conceded" if conceded else "miss" if missed
            else "timeout" if truncated else None
        )
        info = {
            "goals": self.goals,
            "conceded": self.conceded,
            "rebounds": self.rebounds,
            "wall_hits": self.wall_hits,
            "step_count": self.step_count,
            "outcome": outcome,
        }

        if self.render_mode == "human":
            self.render()
        return obs, float(reward), terminated, truncated, info
