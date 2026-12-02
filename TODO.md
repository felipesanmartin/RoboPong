### Common parts
- [x] PPO implementation
    - [x] Training code
    - [x] Eval code
- [x] Camera/CV node that estimates puck position and velocity


### Rebound task
- [x] MuJoCo world setup
    - [x] Surface, UR5e arm, puck, walls
- [-] Gym environment
    - [-] Reward function (should we test different ones?)
- [x] Classical controller

### Air Hockey task
- [x] MuJoCo world setup
    - [x] Surface, UR5e arm, puck, walls
    - [x] Modify back wall and add target zone
- [x] Gym environment (`envs/goal_ur5e_env.py`, `--env goal`)
    - [x] Modify observation (detect goal): not needed while the goal is fixed relative to the robot
    - [x] Reward function (`GoalRewardFunction`)
- [x] Two-arm goal scene (`--env two_arm_goal`) and evaluation of single-arm policies on both arms
- [x] Same wall fix (walls below the table) in the other scenes
- [x] Goal widened to 0.80 m (0.50 m capped scoring at ~25-30%)
- [x] Self-play training against frozen opponents (scripts/selfplay_ur5e.py)