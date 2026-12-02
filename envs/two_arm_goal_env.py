"""Two UR5e arms playing air hockey against each other.

Scene: models/ur5e/hockey_ur5e_two_arm_goal_world.xml, the two-arm table with an end wall
and a 0.50 m goal behind each arm. Arm A (paddle at x = -1.75) defends goal A (x = -2.0)
and attacks goal B (x = +2.0); arm B is mirrored about x = 0. In its own frame each arm
sees exactly the single-arm goal task (GoalUR5eEnv), so a single-arm goal policy can play
either side.

One episode is one point: it ends when either arm scores, the puck leaves the table, or
after max_episode_steps (a draw). A missed shot bounces off the end wall and play goes on.

Observation: arm A's single-arm goal observation, then arm B's, each in its own frame
(2 x 26 with arrival_obs, the default; 2 x 23 without).
Action (4): [vx_a, vy_a, vx_b, vy_b], each pair in that arm's frame.
Reward: arm A's goal reward (+goal, -conceded, strike bonus, aim shaping), so the env is
zero-sum from A's side; arm B's reward is in info["reward_b"] for self-play.
"""

import os
from typing import Any, Dict, Optional, Tuple

import mujoco
import numpy as np
from gymnasium import spaces

from envs.goal_ur5e_env import GOAL_HALF_WIDTH, GOAL_X
from envs.two_arm_ur5e_env import TwoArmHockeyUR5eEnv

_project_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TWO_ARM_GOAL_MODEL = os.path.join(_project_root, "models", "ur5e", "hockey_ur5e_two_arm_goal_world.xml")


class TwoArmGoalUR5eEnv(TwoArmHockeyUR5eEnv):
    """Competitive two-arm air hockey, one point per episode."""

    def __init__(
        self,
        frame_skip: int = 20,
        max_episode_steps: int = 1000,
        render_mode: Optional[str] = None,
        reward_type: str = "goal",
        reward_params: Optional[Dict[str, Any]] = None,
        puck_speed: Tuple[float, float] = (1.0, 4.8),
        arrival_obs: bool = True,
        **kwargs,
    ):
        super().__init__(
            frame_skip=frame_skip,
            max_episode_steps=max_episode_steps,
            render_mode=render_mode,
            reward_type=reward_type,
            reward_params=reward_params,
            model_path=TWO_ARM_GOAL_MODEL,
            **kwargs,
        )
        self.puck_speed = puck_speed
        self.goals = [0, 0]  # goals scored by arm A, arm B
        self.arrival_obs = arrival_obs
        per_arm = 26 if arrival_obs else 23
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(2 * per_arm,), dtype=np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super(TwoArmHockeyUR5eEnv, self).reset(seed=seed)
        self.step_count = 0
        self.goals = [0, 0]
        self.reset_robot_ready()
        for counter in self.rebound_counters + self.hit_counters:
            counter.reset()

        # Serve: the puck heads for a random arm, as in GoalUR5eEnv seen from that arm.
        # options={"receiver": 0 or 1} picks the arm (e.g. to alternate serves in a match).
        receiver_idx = (options or {}).get("receiver", self.np_random.integers(2))
        receiver = self.arms[int(receiver_idx)]
        x_l = self.np_random.uniform(0.0, 1.5)
        y_l = self.np_random.uniform(-0.6, 0.6)
        vx_l = -self.np_random.uniform(*self.puck_speed)
        vy_l = self.np_random.uniform(-1.0, 1.0)
        x, y, vx, vy = receiver.to_local(x_l, y_l, vx_l, vy_l)  # mirroring is its own inverse
        self.data.qpos[self.puck_qpos : self.puck_qpos + 3] = [x + 0.5, y, 0.0]
        self.data.qvel[self.puck_dof : self.puck_dof + 3] = [vx, vy, 0.0]
        mujoco.mj_forward(self.model, self.data)

        for arm, fn in zip(self.arms, self.reward_fns):
            fn.reset(self.local_obs(arm))
        return self._get_obs(), {"receiver": int(receiver_idx)}

    def _advance(self, action: Optional[np.ndarray]):
        self.step_count += 1
        for arm in self.arms:
            arm.drive(self.kin, self.data)
        self.simulate()

        strikes = []
        for arm, rc in zip(self.arms, self.rebound_counters):
            puck_vx = self.puck_local(arm)[2]
            strikes.append(rc.update(arm.contact, self.data.time, valid=puck_vx > 0.3))

        puck_x, puck_y, _, _ = self.get_puck_state(ground_truth=True)
        # Past the end wall's mid-plane is only reachable through the opening
        scored = [
            puck_x > GOAL_X and abs(puck_y) < GOAL_HALF_WIDTH,   # A scores in goal B
            puck_x < -GOAL_X and abs(puck_y) < GOAL_HALF_WIDTH,  # B scores in goal A
        ]
        out = not any(scored) and (abs(puck_y) > 0.95 or abs(puck_x) > 2.2)
        for i in range(2):
            self.goals[i] += int(scored[i])
        terminated = any(scored) or out
        truncated = self.step_count >= self.max_episode_steps

        rewards = []
        for i, (arm, fn) in enumerate(zip(self.arms, self.reward_fns)):
            a_i = None if action is None else action[2 * i : 2 * i + 2]
            rewards.append(fn.compute(
                obs=self.local_obs(arm),
                action=a_i,
                info={
                    "goal_scored": scored[i],
                    "conceded": scored[1 - i],
                    "contact_detected": strikes[i],
                    "terminated": terminated,
                },
            ))

        winner = "a" if scored[0] else "b" if scored[1] else None
        info = {
            "winner": winner,
            "outcome": f"goal_{winner}" if winner else "out" if out else "draw" if truncated else None,
            "goals_a": self.goals[0],
            "goals_b": self.goals[1],
            "strikes_a": self.rebound_counters[0].count,
            "strikes_b": self.rebound_counters[1].count,
            # Keys shared with the other envs, for run_ur5e.py and training monitors
            "rebounds": self.rebound_counters[0].count + self.rebound_counters[1].count,
            "wall_hits": 0,
            "step_count": self.step_count,
            "reward_b": rewards[1],
        }

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), float(rewards[0]), terminated, truncated, info
