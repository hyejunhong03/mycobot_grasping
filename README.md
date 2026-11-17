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
colcon build --packages-select mycobot_280_gazebo mycobot_description
source install/setup.bash
```

## Layout

CLIP–ACT VLA implementation starts with the simulator/controller audit:
[M0 instructions and contracts](experiments/vla/README.md).
Continue with [M1 episode recording and replay](experiments/vla/M1.md).

- `src/mycobot_280_gazebo/` — the ROS2 (ament_python) package: `package.xml`, `setup.py`,
  `setup.cfg`, `launch/`, `worlds/`, `config/`, `urdf/`, `resource/`.
  - `mycobot_280_gazebo/` — the package's Python module: object detection
    (`tabletop_detect.py`, `object_detect.py`), language grounding (`grounding.py`,
    `grounded_detect.py`), gripper control (`gripper.py`, `gripper_gap.py`,
    `grasp_attach.py`), and arm motion (`demo_motion.py`, `kinematics.py`, `go_home.py`).
  - `docs/` — design notes, including the gripper-modeling tradeoff write-up.
- `src/mycobot_description/` — just the `mycobot_280_m5` and `adaptive_gripper` URDF/mesh
  subset of [elephantrobotics/mycobot_ros2](https://github.com/elephantrobotics/mycobot_ros2)
  (BSD 2-Clause), trimmed from the upstream package so this repo can build standalone
  without pulling in meshes for every robot model Elephant Robotics sells.
- `experiments/` — the offline evaluation used for the paper's numbers, run against
  captured scenes rather than a live simulator:
  - `ground_eval.py` + `instructions.py` — grounder comparison across thresholds
    (Fig. 3), using `corpus.txt`/`scenes/` (two-object) and `corpus2.txt`/`scenes2/`
    (three-object).
  - `noise_sweep.py`, `noise_sweep_rigor.py`, `noise_sweep_pct70.py` — synthetic depth-noise
    robustness sweep for the flatness cue and the clip+depth grounder.
  - `figures/` — scripts that regenerate Fig. 3 and Fig. 4 from the logs/data above.
  - `scenes_fig/` — the single captured scene (`cand2_height.npy`, 679 points) behind Fig. 4.

## Run

The default wrist camera view is rotated 90 degrees counterclockwise about its viewing
axis. This applies to the standard launch command and the VLA launch script. To use the
original view, pass `camera_rpy:="0 -1.5708 0" camera_xyz:="0 -0.038 0.04"` explicitly.
The current mount position is `0 -0.038 0.02` m relative to `joint6_flange`, with its z
coordinate lowered by 2 cm from the original mount to show more of the gripper. Restart Gazebo after changing
the camera mount parameters.

```bash
ros2 launch mycobot_280_gazebo gazebo.launch.py                  # simulator only
ros2 launch mycobot_280_gazebo gazebo.launch.py gui:=false       # headless, for scripted/batch runs
```

Pick-and-place demo (homes, picks the cube up, puts it down):

```bash
ros2 launch mycobot_280_gazebo gazebo.launch.py demo:=true
ros2 launch mycobot_280_gazebo gazebo.launch.py object_size:=0.040 demo:=true
```

Language-directed grounding — the paper's core demo. `scene` places objects as
`"colour shape size @x,y"`, semicolon-separated; `grounded_detect` then scores each
candidate against an instruction:

```bash
ros2 launch mycobot_280_gazebo gazebo.launch.py gui:=false detect:=false \
    scene:="red cube 0.025 @0.12,0.12; blue cylinder 0.025 @0.17,0.06"

ros2 run mycobot_280_gazebo grounded_detect --ros-args \
    -p grounder:=clip+depth -p instruction:="the red cube" \
    -p save_crops:="/tmp/crops"
```

Gripper and home pose:

```bash
ros2 run mycobot_280_gazebo gripper open
ros2 run mycobot_280_gazebo gripper close
ros2 run mycobot_280_gazebo go_home
```

Offline evaluation (reproduces the paper's numbers and figures; no simulator needed):

```bash
cd experiments
python3 ground_eval.py hsv clip clip+depth          # Fig. 3 -- grounder comparison
python3 noise_sweep_pct70.py                         # headline noise-robustness result
python3 figures/fig3_redraw.py                       # regenerate Fig. 3
python3 figures/fig4_percentile_robustness.py        # regenerate Fig. 4
```

## Requirements

ROS2 + Gazebo Classic for the simulation itself (`gazebo_ros`, `gazebo_ros2_control`,
`mycobot_description`, ...; see `package.xml`). The offline `experiments/` scripts only
need Python with `numpy`, `opencv-python`, and `matplotlib`; grounder comparisons that use
CLIP additionally need `torch` + `clip`.
