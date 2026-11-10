# mycobot_grasping

Gazebo simulation of the myCobot 280 M5 (adaptive gripper) for language-directed object
grasping: an instruction like "the red cube" is grounded to one of several candidate
objects on a table using CLIP image-text similarity plus a depth-based flatness cue, then
picked up.

This repo itself is a colcon workspace: clone it, `cd` in, and `colcon build` directly
(no separate workspace folder needed).

```bash
git clone https://github.com/hyejunhong03/mycobot_grasping.git
cd mycobot_grasping
colcon build --packages-select mycobot_280_gazebo
source install/setup.bash
```

## Layout

- `src/mycobot_280_gazebo/` — the ROS2 (ament_python) package: `package.xml`, `setup.py`,
  `setup.cfg`, `launch/`, `worlds/`, `config/`, `urdf/`, `resource/`.
  - `mycobot_280_gazebo/` — the package's Python module: object detection
    (`tabletop_detect.py`, `object_detect.py`), language grounding (`grounding.py`,
    `grounded_detect.py`), gripper control (`gripper.py`, `gripper_gap.py`,
    `grasp_attach.py`), and arm motion (`demo_motion.py`, `kinematics.py`, `go_home.py`).
  - `docs/` — design notes, including the gripper-modeling tradeoff write-up.
- `experiments/` — the offline evaluation used for the paper's numbers, run against
  captured scenes rather than a live simulator:
  - `ground_eval.py` + `instructions.py` — grounder comparison across thresholds
    (Fig. 3), using `corpus.txt`/`scenes/` (two-object) and `corpus2.txt`/`scenes2/`
    (three-object).
  - `noise_sweep.py`, `noise_sweep_rigor.py`, `noise_sweep_pct70.py` — synthetic depth-noise
    robustness sweep for the flatness cue and the clip+depth grounder.
  - `figures/` — scripts that regenerate Fig. 3 and Fig. 4 from the logs/data above.
  - `scenes_fig/` — the single captured scene (`cand2_height.npy`, 679 points) behind Fig. 4.

## Requirements

ROS2 + Gazebo Classic for the simulation itself (`gazebo_ros`, `gazebo_ros2_control`,
`mycobot_description`, ...; see `package.xml`). The offline `experiments/` scripts only
need Python with `numpy`, `opencv-python`, and `matplotlib`; grounder comparisons that use
CLIP additionally need `torch` + `clip`.
