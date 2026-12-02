"""Modular Reward Functions and Weight Configurations for UR5e Air Hockey Tasks.

Defines the abstract BaseRewardFunction interface and concrete implementations:
- ReboundRewardFunction: Multi-objective reward for returning/rebounding high-speed pucks.
- GoalScoringRewardFunction: Reward for driving puck toward opponent's goal or target.
- SparseWallHitRewardFunction: +1 each time the puck hits the back wall.
- DenseWallHitRewardFunction: Distance shaping + wall-hit bonus + timestep penalty.
"""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Optional, Tuple

import numpy as np


class BaseRewardFunction(ABC):
    """Abstract base class for modular reward functions."""

    @abstractmethod
    def compute(
        self,
        obs: np.ndarray,
        action: Optional[np.ndarray],
        info: Dict[str, Any],
    ) -> float:
        """Compute scalar reward given the observation, action, and step info dict.

        Args:
            obs: State observation array.
            action: Continuous action array.
            info: Step dictionary containing collision flags, positions, and velocities.

        Returns:
            Scalar reward float.
        """
        raise NotImplementedError

    def reset(self, obs: np.ndarray) -> None:
        """Called by the env on reset. Override if the reward keeps state between steps."""


@dataclass
class ReboundRewardWeights:
    """Configurable reward weights and thresholds for rebound defense tasks.

    Attributes:
        w_align: Reward scale for predictive intercept alignment (default: 2.0).
        sigma_align: Width of intercept alignment tolerance in meters (default: 0.08).
        w_strike: Bonus scale for forward striking based on time-to-impact (default: 1.5).
        target_tti: Target time-to-impact in seconds for strike bonus (default: 0.12).
        sigma_tti: Width of time-to-impact strike window in seconds (default: 0.05).
        w_center: Reward scale for returning to table center when puck departs (default: 0.5).
        sigma_center: Width of centering tolerance in meters (default: 0.20).
        w_rebound: Base bonus on successful forward rebound strike (default: 35.0).
        w_speed: Velocity bonus scale on outgoing puck Vx (default: 3.5).
        w_deflect: Penalty scale on outgoing lateral velocity |Vy| (default: 1.0).
        w_goal_conceded: Penalty when puck crosses defense goal line (default: 25.0).
        w_boundary: Penalty when puck exits arena perimeter (default: 10.0).
        w_action_reg: L2 regularization penalty on action magnitude (default: 0.003).

        puck_approach_vx: Vx threshold below which puck is treated as approaching (default: -0.2 m/s).
        min_rebound_vx: Minimum outgoing puck Vx required to qualify as a rebound (default: 0.3 m/s).
        max_rebound_vel: Maximum puck Vx considered for velocity bonus cap (default: 8.0 m/s).
    """

    # 1. Predictive intercept tracking (approaching puck)
    w_align: float = 2.0
    sigma_align: float = 0.08

    # 2. Dynamic time-to-impact striking
    w_strike: float = 1.5
    target_tti: float = 0.12
    sigma_tti: float = 0.05

    # 3. Defense & centering (departing puck)
    w_center: float = 0.5
    sigma_center: float = 0.20

    # 4. Rebound strike quality
    w_rebound: float = 35.0
    w_speed: float = 3.5
    w_deflect: float = 1.0

    # 5. Failure & boundary penalties
    w_goal_conceded: float = 25.0
    w_boundary: float = 10.0

    # 6. Control regularization
    w_action_reg: float = 0.003

    # Thresholds & limits
    puck_approach_vx: float = -0.2
    min_rebound_vx: float = 0.3
    max_rebound_vel: float = 8.0

    def to_dict(self) -> Dict[str, float]:
        """Convert weights to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReboundRewardWeights":
        """Construct ReboundRewardWeights from dictionary, ignoring unknown keys."""
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: float(v) for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


# Backward-compatibility alias
RewardWeights = ReboundRewardWeights


class ReboundRewardFunction(BaseRewardFunction):
    """Modular reward calculator for air hockey rebound tasks."""

    def __init__(
        self,
        weights: Optional[ReboundRewardWeights] = None,
        base_xe: float = -1.75,
        side_walls: bool = True,
    ):
        self.weights = weights if weights is not None else ReboundRewardWeights()
        self.base_xe = base_xe
        self.side_walls = side_walls

    def compute(
        self,
        obs: np.ndarray,
        action: Optional[np.ndarray],
        info: Dict[str, Any],
    ) -> float:
        """Compute scalar reward for puck interception and rebound."""
        from controllers.classical_ur5e_controller import predict_intercept_y

        w = self.weights
        pad_x, pad_y = float(obs[0]), float(obs[1])
        pad_vx = float(obs[2])
        puck_x, puck_y = float(obs[4]), float(obs[5])
        puck_vx, puck_vy = float(obs[6]), float(obs[7])

        contact_detected = bool(info.get("contact_detected", False))
        side_walls = bool(info.get("side_walls", self.side_walls))

        reward = 0.0

        # 1. Puck approaching (-X): Predictive interception & dynamic TTI striking
        if puck_vx < w.puck_approach_vx:
            y_target = predict_intercept_y(
                puck_x,
                puck_y,
                puck_vx,
                puck_vy,
                paddle_x=self.base_xe,
                side_walls=side_walls,
            )
            # Smooth Gaussian alignment with predicted intercept
            reward += w.w_align * float(
                np.exp(-((pad_y - y_target) ** 2) / (2.0 * (w.sigma_align**2)))
            )

            # Dynamic Time-To-Impact (TTI) forward striking bonus
            tti = (self.base_xe - puck_x) / puck_vx
            if 0.0 < tti < 0.25 and pad_vx > 0.0:
                tti_bell = float(
                    np.exp(-((tti - w.target_tti) ** 2) / (2.0 * (w.sigma_tti**2)))
                )
                reward += w.w_strike * pad_vx * tti_bell

        # 2. Puck departing (+X): Smooth return to center
        else:
            reward += w.w_center * float(
                np.exp(-(pad_y**2) / (2.0 * (w.sigma_center**2)))
            )

        # 3. Rebound bonus: puck was struck and is moving forward (+X)
        if contact_detected and puck_vx > w.min_rebound_vx:
            speed_bonus = w.w_speed * min(puck_vx, w.max_rebound_vel)
            deflect_pen = w.w_deflect * abs(puck_vy)
            reward += w.w_rebound + speed_bonus - deflect_pen

        # 4. Termination penalties
        if puck_x < -1.95:
            # Goal conceded (missed puck)
            reward -= w.w_goal_conceded
        elif (side_walls and abs(puck_y) > 0.95) or (
            not side_walls and abs(puck_y) > 1.45
        ):
            reward -= w.w_boundary

        # 5. Action regularization (energy penalty)
        if action is not None:
            reward -= w.w_action_reg * float(np.sum(action**2))

        return float(reward)


class GoalScoringRewardFunction(BaseRewardFunction):
    """Modular reward calculator for scoring goals into an opponent target."""

    def __init__(
        self,
        target_pos: Tuple[float, float] = (1.85, 0.0),
        goal_reward: float = 100.0,
        dist_scale: float = 2.0,
        velocity_scale: float = 5.0,
        action_reg: float = 0.003,
    ):
        self.target_pos = target_pos
        self.goal_reward = goal_reward
        self.dist_scale = dist_scale
        self.velocity_scale = velocity_scale
        self.action_reg = action_reg

    def compute(
        self,
        obs: np.ndarray,
        action: Optional[np.ndarray],
        info: Dict[str, Any],
    ) -> float:
        """Compute reward for driving puck toward opponent's goal."""
        puck_x, puck_y = float(obs[4]), float(obs[5])
        puck_vx, puck_vy = float(obs[6]), float(obs[7])

        dist_to_goal = float(
            np.hypot(self.target_pos[0] - puck_x, self.target_pos[1] - puck_y)
        )
        reward = -self.dist_scale * dist_to_goal

        # Bonus for forward velocity toward target
        if puck_vx > 0:
            reward += self.velocity_scale * puck_vx

        # Goal scored condition (reached goal line within goal width)
        if puck_x >= self.target_pos[0] and abs(puck_y - self.target_pos[1]) < 0.25:
            reward += self.goal_reward

        if action is not None:
            reward -= self.action_reg * float(np.sum(action**2))

        return float(reward)


class SparseWallHitRewardFunction(BaseRewardFunction):
    """Gives hit_reward each time the puck hits the back wall."""

    def __init__(self, hit_reward: float = 1.0):
        self.hit_reward = hit_reward

    def compute(
        self,
        obs: np.ndarray,
        action: Optional[np.ndarray],
        info: Dict[str, Any],
    ) -> float:
        return self.hit_reward if info.get("wall_hit", False) else 0.0


@dataclass
class DenseWallHitRewardWeights:
    """Weights for DenseWallHitRewardFunction.

    Attributes:
        w_eef_puck: Weight on the lateral paddle-to-puck distance (per meter).
        w_puck_wall: Weight on the puck-to-back-wall distance (per meter).
        w_wall_hit: Bonus each time the puck hits the back wall.
        w_time: Constant penalty every step.
        w_miss: Penalty when the puck gets past the robot or leaves the table.
    """

    w_eef_puck: float = 2.0
    w_puck_wall: float = 0.2
    w_wall_hit: float = 30.0
    w_time: float = 0.01
    w_miss: float = 100.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DenseWallHitRewardWeights":
        valid_keys = {f.name for f in fields(cls)}
        unknown = set(data) - valid_keys
        if unknown:
            raise ValueError(f"Unknown dense reward weights: {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in data.items()})


class DenseWallHitRewardFunction(BaseRewardFunction):
    """Wall-hit bonus, miss penalty and time penalty, plus distance shaping.

    The distance terms use potential-based shaping, so they speed up learning without
    changing which policy is optimal (Ng et al., 1999).
    """

    def __init__(
        self,
        weights: Optional[DenseWallHitRewardWeights] = None,
        back_wall_x: float = 1.95,
        gamma: float = 0.99,
    ):
        self.weights = weights if weights is not None else DenseWallHitRewardWeights()
        self.back_wall_x = back_wall_x
        self.gamma = gamma
        self.prev_phi: Optional[float] = None

    def potential(self, obs: np.ndarray) -> float:
        # Lateral distance only, since the paddle has little reach in x
        eef_puck_dist = abs(float(obs[5]) - float(obs[1]))
        puck_wall_dist = max(0.0, self.back_wall_x - float(obs[4]))
        return -self.weights.w_eef_puck * eef_puck_dist - self.weights.w_puck_wall * puck_wall_dist

    def reset(self, obs: np.ndarray) -> None:
        self.prev_phi = self.potential(obs)

    def compute(
        self,
        obs: np.ndarray,
        action: Optional[np.ndarray],
        info: Dict[str, Any],
    ) -> float:
        w = self.weights
        terminated = bool(info.get("terminated", False))

        # Terminal states have zero potential so the shaping stays unbiased
        phi = 0.0 if terminated else self.potential(obs)
        prev_phi = self.potential(obs) if self.prev_phi is None else self.prev_phi
        reward = self.gamma * phi - prev_phi
        self.prev_phi = phi

        reward -= w.w_time
        if info.get("wall_hit", False):
            reward += w.w_wall_hit
        # The two-arm env sets 'missed' so a lost puck is penalized once, not once per arm
        if info.get("missed", terminated):
            reward -= w.w_miss
        return float(reward)


def predict_goal_line_y(
    puck_x: float,
    puck_y: float,
    puck_vx: float,
    puck_vy: float,
    goal_line_x: float = 1.89,
    wall_y: float = 0.79,
) -> float:
    """Y where a puck moving in +x reaches goal_line_x, folding in side-wall bounces.

    goal_line_x and wall_y are limits for the puck centre (wall faces minus the 0.06 m
    puck radius).
    """
    t = max(0.0, goal_line_x - puck_x) / max(puck_vx, 1e-6)
    y = puck_y + puck_vy * t
    # Mirror reflections between the side walls: the path repeats every 4 * wall_y
    m = (y + wall_y) % (4.0 * wall_y)
    return m - wall_y if m <= 2.0 * wall_y else 3.0 * wall_y - m


@dataclass
class GoalRewardWeights:
    """Weights for GoalRewardFunction (air hockey: score into the opponent's goal).

    Attributes:
        w_goal: Bonus when the puck enters the opponent's goal.
        w_conceded: Penalty when the puck gets past the robot or leaves the table.
        w_hit: Small bonus for each forward strike of the puck.
        w_aim: Shaping: potential when the puck is heading for the goal mouth.
        sigma_aim: Width (m) of the aim bell around the goal centre at the goal line.
        min_shot_vx: Puck +x speed (m/s) needed to count as a shot.
        w_time: Constant penalty every step (score sooner).
        w_action_reg: L2 penalty on actions.
    """

    w_goal: float = 10.0
    w_conceded: float = 10.0
    w_hit: float = 0.5
    w_aim: float = 3.0
    sigma_aim: float = 0.30
    min_shot_vx: float = 0.3
    w_time: float = 0.005
    w_action_reg: float = 0.001

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GoalRewardWeights":
        valid_keys = {f.name for f in fields(cls)}
        unknown = set(data) - valid_keys
        if unknown:
            raise ValueError(f"Unknown goal reward weights: {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in data.items()})


class GoalRewardFunction(BaseRewardFunction):
    """Goal scored / conceded, a small strike bonus, and aim shaping.

    The aim term is potential-based (Ng et al., 1999): the potential is high while the
    puck is moving toward the goal mouth, so a well-aimed strike is rewarded the moment it
    happens instead of ~2 s later when the puck arrives, without changing which policy is
    optimal. Uses info keys 'goal_scored', 'conceded', 'contact_detected', 'terminated'.
    """

    def __init__(
        self,
        weights: Optional[GoalRewardWeights] = None,
        gamma: float = 0.99,
        goal_line_x: float = 1.89,
        wall_y: float = 0.79,
    ):
        self.weights = weights if weights is not None else GoalRewardWeights()
        self.gamma = gamma
        self.goal_line_x = goal_line_x
        self.wall_y = wall_y
        self.prev_phi: Optional[float] = None

    def potential(self, obs: np.ndarray) -> float:
        w = self.weights
        puck_x, puck_y, puck_vx, puck_vy = (float(v) for v in obs[4:8])
        if puck_vx < w.min_shot_vx:
            return 0.0
        y = predict_goal_line_y(puck_x, puck_y, puck_vx, puck_vy, self.goal_line_x, self.wall_y)
        return w.w_aim * float(np.exp(-(y**2) / (2.0 * w.sigma_aim**2)))

    def reset(self, obs: np.ndarray) -> None:
        self.prev_phi = self.potential(obs)

    def compute(
        self,
        obs: np.ndarray,
        action: Optional[np.ndarray],
        info: Dict[str, Any],
    ) -> float:
        w = self.weights
        terminated = bool(info.get("terminated", False))

        # Terminal states have zero potential so the shaping stays unbiased
        phi = 0.0 if terminated else self.potential(obs)
        prev_phi = self.potential(obs) if self.prev_phi is None else self.prev_phi
        reward = self.gamma * phi - prev_phi
        self.prev_phi = phi

        if info.get("goal_scored", False):
            reward += w.w_goal
        if info.get("conceded", False):
            reward -= w.w_conceded
        if info.get("contact_detected", False):
            reward += w.w_hit
        reward -= w.w_time
        if action is not None:
            reward -= w.w_action_reg * float(np.sum(np.square(action)))
        return float(reward)


REWARD_TYPES = ("rebound", "sparse", "dense", "goal")


def make_reward_function(
    reward_type: str,
    params: Optional[Dict[str, Any]] = None,
    base_xe: float = -1.75,
    side_walls: bool = True,
    back_wall_x: float = 1.95,
) -> BaseRewardFunction:
    """Build a reward function by name, using params as its weights."""
    params = dict(params or {})
    if reward_type == "rebound":
        return ReboundRewardFunction(
            weights=ReboundRewardWeights.from_dict(params),
            base_xe=base_xe,
            side_walls=side_walls,
        )
    if reward_type == "sparse":
        return SparseWallHitRewardFunction(**params)
    if reward_type == "dense":
        gamma = float(params.pop("gamma", 0.99))
        return DenseWallHitRewardFunction(
            weights=DenseWallHitRewardWeights.from_dict(params),
            back_wall_x=back_wall_x,
            gamma=gamma,
        )
    if reward_type == "goal":
        gamma = float(params.pop("gamma", 0.99))
        return GoalRewardFunction(weights=GoalRewardWeights.from_dict(params), gamma=gamma)
    raise ValueError(f"Unknown reward_type {reward_type!r}; expected one of {REWARD_TYPES}")
