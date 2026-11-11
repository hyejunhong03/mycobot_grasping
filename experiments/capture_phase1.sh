#!/usr/bin/env bash
# Captures the scenes behind Phase 1 of the shape-generalisation experiment: all five
# SPAWNABLE_SHAPES, at the three sizes the original corpora use (0.020/0.025/0.035), each
# at two single-object positions -- box/cylinder/sphere as a same-pipeline consistency
# check against the published numbers, prism/cone as the actual new measurement.
#
# One object per scene, not paired two-object scenes like the original corpora: the arm-
# mounted camera's view has to be earned by an explicit "look" step (see go_look.py), and
# getting that to frame two objects at once needs a camera pose this ported repo's launch
# defaults do not reproduce (no occlusion-free two-object capture was ever reproduced here
# -- see the Phase 1 report for what was tried). A single well-centred object per scene
# sidesteps that gap entirely and is all a geometry-only flatness reading needs.
#
# The sequencing below exists because of a real bug this uncovered: demo_motion's own
# look-then-detect races its detect node against its own look trajectory, so a capture
# taken through pick_source:=grounded, demo:=true can land mid-transit -- a crop pointed
# between home and the table, badly off-centre or clipped, with nothing in any log to say
# so. go_look.py is run here as its own step specifically so the arm is confirmed to have
# *finished* moving (its process exits only after the trajectory result comes back) before
# grounded_detect ever subscribes to a frame.
#
# Reuses grounded_detect's save_crops (scene.json + cand*_height.npy -- see the
# generalisation this got in grounded_detect.py) rather than a bespoke capture node, so a
# scene captured here is shaped the same way ground_eval.py already expects.
#
# Run from the repo root or from here; re-running skips any scene already captured, so an
# interrupted batch resumes rather than re-paying for every scene that already landed.
set -o pipefail
cd "$(dirname "$0")/.."
# Not set -u: install/setup.bash (and the ROS underlay it chains to) reads several
# COLCON_*/AMENT_* variables without defaulting them first, which set -u treats as a fatal
# "unbound variable" and exits the whole script right here, before anything is launched.
source install/setup.bash
OUT=experiments/scenes_phase1
mkdir -p "$OUT"

cleanup() {
  pkill -INT -f "ros2 launch" >/dev/null 2>&1
  sleep 3
  # The first full run of this script left every single one of these 21 launch processes
  # alive: SIGINT alone doesn't reliably make `ros2 launch` exit once its gzserver child is
  # gone, so without a SIGKILL fallback they just pile up in the background for the rest of
  # the batch, each still holding a live DDS participant.
  pkill -9 -f "ros2 launch" >/dev/null 2>&1
  pkill -9 -f gzserver >/dev/null 2>&1
  pkill -9 -f gzclient >/dev/null 2>&1
  # Killing the launch process does not touch the *nodes* it started as their own OS
  # processes -- go_home, grasp_attach, robot_state_publisher, spawn_entity.py and the
  # rest just get reparented and keep running. That turned out to be the real failure
  # mode behind this whole script: go_home/grasp_attach alone piled up to 40+ processes
  # over one run, each left spinning on an actionlib wait that will now never resolve, and
  # together they drove the load average from ~1 to ~40 and made every later scene's
  # "look"/"detect" timeouts fire for a reason no single scene's own log could show.
  pkill -9 -f "mycobot_280_gazebo/lib" >/dev/null 2>&1
  pkill -9 -f robot_state_publisher >/dev/null 2>&1
  pkill -9 -f spawn_entity >/dev/null 2>&1
  sleep 1
  # Those accumulated launch processes are also what filled /dev/shm with FastRTPS's
  # shared-memory transport files and named semaphores (fastrtps_*, sem.fastrtps_*):
  # contention over those is what actually broke roughly half of that first run's scenes,
  # each timing out waiting for a frame that never arrived, with nothing in any one scene's
  # own log to explain why. Safe to remove unconditionally even now that the processes
  # above are confirmed dead: a segment still in use stays mapped for whoever holds it open
  # even once its directory entry is gone (POSIX unlink semantics), so this can only affect
  # a *new* process trying to attach to a name that is now gone, which is exactly what a
  # fresh scene's processes are about to create for themselves anyway.
  rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_* 2>/dev/null
}
trap cleanup EXIT

capture() {
  name=$1; scene=$2
  dir="$OUT/$name"
  if [ -f "$dir/scene.json" ]; then
    echo "== $name: already captured, skipping =="
    return
  fi
  echo "== $name: $scene =="
  rm -rf "$dir"
  cleanup
  setsid ros2 launch mycobot_280_gazebo gazebo.launch.py gui:=false detect:=false \
      scene:="$scene" > "/tmp/phase1_launch_$name.log" 2>&1 &
  sleep 18   # spawn + go_home settle -- controller bring-up has been taking noticeably
             # longer than the 10 s this started at, likely system load from hours of
             # repeated launches; the retry run's "LOOK FAILED"s were go_look's own 15 s
             # timeout firing before go_home had even finished, not a real fault in it
  if ! timeout 25 ros2 run mycobot_280_gazebo go_look > "/tmp/phase1_look_$name.log" 2>&1; then
    echo "   LOOK FAILED -- see /tmp/phase1_look_$name.log"
    return
  fi
  timeout 20 ros2 run mycobot_280_gazebo grounded_detect --ros-args \
      -p grounder:=hsv -p instruction:="the red cube" \
      -p save_crops:="$dir" > "/tmp/phase1_detect_$name.log" 2>&1
  if [ -f "$dir/scene.json" ]; then
    echo "   saved"
  else
    echo "   FAILED -- see /tmp/phase1_detect_$name.log"
  fi
}

SIZES="020 025 035"
POS_A="0.18,0.0"
POS_B="0.16,0.0"

for size in $SIZES; do
  sz="0.$size"
  for shape in box cylinder; do
    capture "${shape}_s${size}_a" "red $shape $sz @$POS_A"
  done
  # sphere gets the same two positions as prism/cone (not just one, like box/cylinder
  # above): whether cone's flatness band can be split off from sphere's rather than
  # sharing one, rather than just whether depth answers "flat vs. not", needs sphere's own
  # spread measured at matching N -- three sphere instances at one position was no basis
  # to compare against cone's six at two.
  for shape in sphere prism cone; do
    capture "${shape}_s${size}_a" "red $shape $sz @$POS_A"
    capture "${shape}_s${size}_b" "red $shape $sz @$POS_B"
  done
done
