# Dual-Arm Motion Planner

A motion planning system for coordinating two robotic arms in a shared
workspace, implemented in Python. The system computes collision-free
paths for pick-and-place tasks, including dynamic mid-air object
handoffs between arms.

**Tech Stack:** Python · NumPy · RRT* · Forward/Inverse Kinematics · Robotics Control

## Demo

### Lab Experiments

| Sequential Execution | Parallel Execution |
|---|---|
| [▶️ Watch](https://drive.google.com/file/d/1tADxAyCs8wMl5bzJIx-BQLnovZc56NSQ/view?usp=drive_link) | [▶️ Watch]([outputs/exp2.mp4](https://drive.google.com/file/d/1UzmMJqu2S-4oXQVdrlpGsGRGNhbwByy3/view?usp=drive_link)) |

**Sequential Task**

![Experiment 1](outputs/exp1/exp1gif.gif)

**Parallel Execution**

![Experiment 2](outputs/exp2withgif/exp2gif.gif)

## Results

| | Sequential | Parallel |
|---|---|---|
| Avg Planning Time | 3.3 sec | 1.46 sec |
| Avg Execution Time | 2:15 min | 1:10 min |
| Total | 2:18 min | 1:11 min |

Parallel execution with path caching cut both planning and execution
time roughly in half. Each figure is averaged over 100 runs.

## What I Built

This project was built on top of a provided robotics framework that
handled base environment setup, robot interface, and kinematics
primitives. My contributions were the planning logic, optimizations,
and parallel execution system:

**RRT* with O(N log N) Cost Propagation**  
The default RRT* rewiring step iterates over the entire tree to
propagate updated costs — O(N) per rewire. I replaced this with a
children map per vertex so each propagation lookup is O(1), bringing
the full rewiring pass down to O(N log N). I also moved the cost
check before the edge validity check, since it's cheaper and filters
out most candidates early.

**Dynamic Handoff Planner**  
To pass objects between arms mid-air, I built a 3D grid search that
finds a valid "handshake" configuration for both robots. It starts
from the midpoint between the two robot bases in the XY plane, then
expands outward in increasing steps until it finds a position both
arms can reach. At each candidate point it computes the target
end-effector orientation (arms facing each other, one rotated 90°),
applies a 5 cm offset so the grippers don't overlap, transforms to
each robot's base frame, solves inverse kinematics, normalizes joint
angles to [−π, π], and validates the result before accepting it.

**Parallel Arm Execution**  
In the sequential version both arms take turns; in the parallel
version they move simultaneously wherever safe. I introduced a virtual
wall (`env.wall`) that partitions the workspace along the x-axis — the
right robot's wall is positioned at the left robot's meeting point and
vice versa. The wall is activated during path planning phases so RRT*
naturally avoids the other arm's half, then deactivated during the
handoff itself. Implementing this required a synchronized dual-path
logger and a path interpolation function that pads the shorter path
by repeating its final configuration so both arms step together in
the visualizer and on the physical robot.

**Path Caching**  
For the first cube, all paths are computed fresh using RRT*: start →
cube, cube → meeting point, meeting point → zone B, and their
reverses. From the second cube onward, only the path from the first
cube's approach position to the current cube is recomputed; everything
else is served from cache. This drops per-step planning time from
~0.6–0.9 seconds to the order of 10⁻⁵ seconds for all reused
segments, and scales well with cube count.

## How It Works

Each cube transfer follows this sequence:

1. Right arm plans to approach position above the cube (0.14 m + half
   cube height above table), descends, grasps, and lifts
2. Right arm moves to the handshake position at the workspace midpoint
3. Left arm moves to its mirrored handshake position
   *(steps 2–3 run in parallel in Experiment 2)*
4. Left arm advances 8 cm to grip the cube; right arm opens and
   retreats 10 cm
5. Left arm carries the cube to zone B and places it
   *(overlaps with right arm moving to next cube in Experiment 2)*

## Project Structure
```bash
├── main.py                # Entry point, task orchestration
├── planners.py            # RRT* implementation and path caching
├── RRTTree.py             # Tree data structure with children map
├── environment.py         # Workspace, wall constraint, collision checking
├── building_blocks.py     # Block definitions and placement logic
├── kinematics.py          # Forward kinematics
├── inverse_kinematics.py  # IK solver
├── robot_interface.py     # Low-level arm control interface
├── Experiment.py          # Experiment runner and timing
├── visualizer.py          # 3D workspace visualization
├── plan_fixed.json        # Pre-computed reference plan
└── outputs/               # Execution logs, plans, and demo recordings
```


## Running

```bash
python main.py
```

For the live robot demo:

```bash
python live_demo.py
```
