# RoboPong: UR5e Air Hockey Rebound Simulation

MuJoCo simulation and control of a 6-DOF Universal Robots UR5e manipulator playing air hockey. The robot intercepts and rebounds high-speed pucks (up to 4.8 m/s) with both classical control and reinforcement learning (PPO).

---

## Quick Start

Create and activate your Python virtual environment and run from the `RoboPong/` root directory:

```bash
# Navigate to RoboPong directory and activate virtual environment
git clone https://github.com/felipesanmartin/RoboPong.git
cd RoboPong
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Directory Structure

```
RoboPong/
├── configs/                           # Experiment and PPO hyperparameters
│   └── ppo_config.yaml
├── controllers/                       # Task-space controllers and robot kinematics
│   ├── __init__.py
│   ├── classical_ur5e_controller.py   # Ballistic trajectory prediction & classical controller
│   └── ur5e_kinematics.py             # Damped Least Squares (DLS) kinematics solver
├── envs/                              # Gymnasium simulation environments
│   ├── __init__.py
│   ├── base_ur5e_env.py               # Abstract BaseUR5eEnv (kinematics, physics substepping, perception)
│   ├── hockey_ur5e_env.py             # 23-DOF HockeyUR5eEnv rebound task environment
│   └── rewards.py                     # Modular reward classes (BaseRewardFunction, Rebound, GoalScoring)
├── vision/                            # Camera & perception tools
│   ├── __init__.py
│   └── puck_detector.py               # Bird's-eye camera puck color detector
├── scripts/                           # Main training and execution entry points
│   ├── train_ur5e.py                  # Vectorized parallel PPO training
│   └── run_ur5e.py                    # Trained policy evaluator & interactive visualizer
├── models/                            # Simulation descriptions and meshes
│   └── ur5e/
│       ├── hockey_ur5e_base.xml       # Base setup: table surface, lighting, cameras, UR5e robot (no walls)
│       ├── ur5e_paddle.xml            # Modular UR5e arm with hockey striker paddle & PD actuators
│       ├── hockey_puck.xml            # Modular 3-DOF planar air hockey puck
│       ├── back_wall.xml              # Modular solid front/rebound wall (+X = 2.0 m)
│       ├── side_walls.xml             # Modular lateral boundary rebound walls (Y = +/- 0.90 m)
│       ├── back_with_goal.xml         # Modular back wall with 0.50 m goal opening & target sensor
│       ├── hockey_ur5e_world.xml      # Open-court rebound arena (base + puck + back_wall)
│       ├── hockey_ur5e_world_walled.xml # Walled rebound arena (base + puck + back_wall + side_walls)
│       ├── hockey_ur5e_goal_world.xml # Air hockey goal shooting arena (base + puck + back_with_goal + side_walls)
│       └── assets/                    # Robot link 3D mesh assets (.obj)
└── saved_models/                      # Checkpoints, logs, and evaluation models
    └── ur5e_ppo/
```

---

## Executables & Usage

### 1. Classical Controller (`controllers/classical_ur5e_controller.py`)

Deterministic task-space controller utilizing analytic trajectory reflection prediction, Damped Least Squares (DLS) inverse kinematics, and gravity compensation feedforward.

* **Basic Intercept (with side walls):**
  ```bash
  python3 controllers/classical_ur5e_controller.py --side_walls true
  ```
* **Camera-Based Tracking (using top-down color detector):**
  ```bash
  python3 controllers/classical_ur5e_controller.py --side_walls true --use_camera
  ```
* **Headless Evaluation Mode (5 episodes):**
  ```bash
  python3 controllers/classical_ur5e_controller.py --side_walls true --headless --episodes 5
  ```

---

### 2. Train UR5e (`scripts/train_ur5e.py`)

Trains a continuous-action Proximal Policy Optimization (PPO) agent using Stable-Baselines3 with parallel vectorized environments (`SubprocVecEnv`).

* **Start Training (default 1M timesteps across 8 parallel envs):**
  ```bash
  python3 scripts/train_ur5e.py --num_envs 8 --timesteps 1000000
  ```
* **Quick Test Training (e.g., 20k steps, 2 envs):**
  ```bash
  python3 scripts/train_ur5e.py --num_envs 2 --timesteps 20000
  ```
* Checkpoints and logs are saved automatically to `saved_models/ur5e_ppo/`.

---

### Play the air hockey goal game

The goal game and the saved goal/self-play models need the Python 3.11 environment
(MuJoCo 4, NumPy 2). Set it up once, as described at the top of `requirements-two-arm.txt`:

```bash
python3 -m pip install --user uv
uv python install 3.11
uv venv .venv311 --python 3.11
source .venv311/bin/activate
uv pip install -r requirements-two-arm.txt
```

Each command opens the MuJoCo viewer; add `--headless --episodes 100` to skip the viewer
and just print the score.

* **Single player: the robot shoots at the goal.** One shot per episode; the summary
  prints the goal / miss / concede rates.
  ```bash
  python3 scripts/run_ur5e.py --env goal --episodes 10 \
      --model_path saved_models/ur5e_ppo_goal_wide/best_model/best_model.zip
  ```
* **PPO vs the classical controller.** Arm A (left, defends the blue goal) is the
  self-play PPO policy; arm B (right, defends the orange goal) is the classical controller,
  which moves its paddle to where the puck will cross its paddle line. One episode is one
  point and the serve alternates; the summary prints A wins / B wins / draws.
  ```bash
  python3 scripts/run_ur5e.py --env two_arm_goal --episodes 10 \
      --model_path saved_models/ur5e_selfplay/best_model/best_model.zip --opponent classical
  ```
  For the policy before self-play, use
  `--model_path saved_models/ur5e_ppo_goal_wide/best_model/best_model.zip`
  (100 points: self-play 25 won / 28 lost / 47 draws; before self-play 13 / 65 / 22).
* **Record a match to mp4** (scoreboard included; `--camera top_down` for a bird's-eye view):
  ```bash
  python3 scripts/record_match.py --points 8 --out videos/selfplay_vs_classical.mp4
  ```

---

### Air hockey goal task (`--env goal`)

Single arm, same 2-dim action as the rebound task, in `hockey_ur5e_goal_world.xml`
(0.80 m goal opening in the far wall; it was 0.50 m, which needed ~±4 mm paddle precision and capped
scoring near 25-30%; at 0.80 m the best models score ~45%). The observation is the 23-dim rebound observation
plus the puck's predicted arrival at the paddle line (y, vy and time, after side-wall
bounces): 26 dims. Older 23-input models still run (they get the first
23 entries); `--init_from` turns one into a 26-input model with identical behaviour. Each episode is one
shot: it ends on a goal, a miss (puck hits the far wall beside the goal), a conceded puck
(past the robot or off the table), or the time limit. Reward (`envs/rewards.py`,
`GoalRewardFunction`, weights in `configs/ppo_config.yaml` under `reward.goal`): +10 goal,
-10 conceded, +0.5 per strike, potential-based aim shaping for a puck heading for the goal
mouth, and small time and action penalties.

* **Train from an existing 23-input policy, with a goal-width curriculum**
  (goal half-width 0.45 m, narrowed by 0.05 m each time the training goal rate reaches 50%):
  ```bash
  python3 scripts/train_ur5e.py --env goal --timesteps 5000000 \
      --init_from saved_models/ur5e_ppo/best_model/best_model.zip \
      --goal_curriculum 0.45 0.25 0.05 --save_dir saved_models/ur5e_ppo_goal_arrival
  ```
* **Evaluate (goal / concede rates):**
  ```bash
  python3 scripts/run_ur5e.py --env goal --headless --episodes 100
  ```

---

### Two-arm air hockey match (`--env two_arm_goal`)

`hockey_ur5e_two_arm_goal_world.xml`: the two-arm table with a 0.80 m goal behind each arm
(`envs/two_arm_goal_env.py`). Each arm sees the single-arm goal task in its own frame, so
any single-arm (23- or 26-input) policy can play either side, and `--opponent classical`
puts the classical controller on arm B. One episode is one point: it ends on
a goal or after 1000 steps (20 s, a draw); the serve alternates between the arms.
Walls are 0.30 m thick and reach 0.2 m below the table: with walls resting on the table,
a puck pinned more than 3 cm into a wall got a vertical contact normal and slid through.

```bash
python3 scripts/run_ur5e.py --env two_arm_goal --episodes 20                    # goal model on both arms
python3 scripts/run_ur5e.py --env two_arm_goal --headless --episodes 100 \
    --model_path saved_models/ur5e_ppo_goal/ppo_ur5e_final.zip \
    --opponent saved_models/ur5e_ppo/best_model/best_model.zip              # arm A vs arm B
```

---

### Self-play (`scripts/selfplay_ur5e.py`)

Arm A (the learner) plays points against arm B, drawn each point from a pool of its own past
snapshots (newest 50%, hand-written blocker 15%, older ones the rest) (`envs/selfplay_env.py`).
Every 500k steps the learner joins the pool and plays 40 points against two fixed opponents,
the blocker and the starting model; `best_model.zip` is the snapshot with the best average
win-minus-loss rate against them (history in `logs/benchmarks.json`). The result is an
ordinary 26-input goal policy, so `run_ur5e.py` runs it on either env.

```bash
python3 scripts/selfplay_ur5e.py --init saved_models/ur5e_ppo_goal_wide/best_model/best_model.zip \
    --timesteps 10000000                                                  # ~4-5 h on 8 envs
python3 scripts/run_ur5e.py --env two_arm_goal --episodes 20 \
    --model_path saved_models/ur5e_selfplay/best_model/best_model.zip \
    --opponent saved_models/ur5e_ppo_goal_wide/best_model/best_model.zip  # watch new vs old
```

---

### 3. Run UR5e (`scripts/run_ur5e.py`)

Visualizes and evaluates a trained PPO policy in the interactive MuJoCo GUI. Automatically searches for checkpoints in `saved_models/ur5e_ppo/`.

* **Run Default Best Model:**
  ```bash
  python3 scripts/run_ur5e.py
  ```
* **Run a Specific Checkpoint:**
  ```bash
  python3 scripts/run_ur5e.py --model_path saved_models/ur5e_ppo/best_model/best_model.zip
  ```
* **Run with Bird's-Eye Camera Detector:**
  ```bash
  python3 scripts/run_ur5e.py --use_camera
  ```
* **Headless Evaluation Mode:**
  ```bash
  python3 scripts/run_ur5e.py --headless --episodes 10
  ```
