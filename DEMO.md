# Live demo

## Setup

Activate the project environment once per terminal:

```bash
cd RoboPong
source .venv/bin/activate
```

## Single arm

PPO, rebound reward (the policy in the single-arm plots):

```bash
python3 scripts/run_ur5e.py --reward rebound --model_path saved_models/ur5e_ppo/ppo_ur5e_final.zip
```

Classical controller:

```bash
python3 controllers/classical_ur5e_controller.py --side_walls true
```

## Two-arm game

PPO, individual rewards: each arm runs the single-arm sparse-reward policy (the policy in the two-arm plots):

```bash
python3 scripts/run_ur5e.py --env two_arm --reward sparse --independent --model_path saved_models/ur5e_ppo_sparse/ppo_ur5e_final.zip
```

Classical controller on both arms:

```bash
python3 controllers/classical_two_arm_controller.py
```

## Goal game

Single player, the robot shoots at the goal:

```bash
python3 scripts/run_ur5e.py --env goal --episodes 10 --model_path saved_models/ur5e_ppo_goal_wide/best_model/best_model.zip
```

Match, self-play PPO (arm A, left) vs the classical controller (arm B, right):

```bash
python3 scripts/run_ur5e.py --env two_arm_goal --episodes 10 --model_path saved_models/ur5e_selfplay/best_model/best_model.zip --opponent classical
```

Match, self-play PPO vs the policy before self-play:

```bash
python3 scripts/run_ur5e.py --env two_arm_goal --episodes 10 --model_path saved_models/ur5e_selfplay/best_model/best_model.zip --opponent saved_models/ur5e_ppo_goal_wide/best_model/best_model.zip
```