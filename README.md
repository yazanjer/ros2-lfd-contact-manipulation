# Learning from Demonstration for Contact-Rich Manipulation (ROS2 + MuJoCo)

Force-aware behaviour cloning for a contact-rich pushing task, with ROS2 nodes
for simulation, demonstration recording and policy execution.

**Status: in progress (started December 2026).** The MuJoCo task, scripted
demonstrator and behaviour-cloning pipeline run and produce the results below.
The ROS2 package is written but has not yet been built and run on a ROS2
install. Isaac Sim port and a 6/7-DoF arm are next.

## Task

A 2-DoF planar arm with a spherical fingertip pushes a box to a randomised goal.
The observation combines joint state, fingertip and box positions, the goal and
the 3-axis fingertip contact force from a MuJoCo force sensor. Actions are
Cartesian fingertip deltas tracked by joint position control (20 Hz).

## Results so far (150 demos, 50 evaluation episodes, 3 seeds)

| Policy | Seed 0 | Seed 1 | Seed 2 | Mean success |
|---|---|---|---|---|
| Scripted demonstrator | 0.98 | – | – | – |
| BC, force-aware | 0.96 | 0.74 | 0.94 | 0.88 |
| BC, force-blind | 0.82 | 0.58 | 0.96 | 0.79 |

The force channel helps on average, but not on every seed; more seeds and a
harder contact task are needed before drawing conclusions. Raw numbers are in
`lfd/results/`.

## Run

```bash
python -m venv .venv && .venv/bin/pip install mujoco numpy torch
cd lfd && ../.venv/bin/python train_bc.py --demos 150 --seed 0
```

ROS2 (Humble/Jazzy), from `ros2_ws/` (untested so far):

```bash
colcon build && source install/setup.bash
export LFD_DIR=$PWD/../lfd
ros2 run lfd_manip sim_bridge &
ros2 run lfd_manip bc_policy --ros-args -p checkpoint:=$LFD_DIR/runs/force_aware.pt
```

Topics: `/joint_states`, `/tip_wrench` (WrenchStamped), `/task_state`, `/tip_target` (PointStamped).
`demo_recorder` saves teleoperated demonstrations from these topics to `.npz`.

## Roadmap

- [x] MuJoCo contact task with force sensing, scripted demonstrator
- [x] Behaviour cloning, force-aware vs force-blind comparison
- [ ] Build and run the ROS2 nodes end to end
- [ ] Diffusion policy baseline
- [ ] Isaac Sim / Isaac Lab port with a Franka arm; peg-in-hole insertion
