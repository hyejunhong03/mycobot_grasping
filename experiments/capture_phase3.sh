#!/usr/bin/env bash
# Captures the scenes behind Phase 3 of the shape-generalisation experiment: two-object
# scenes pairing a new shape (prism/cone) against an existing one (box/cylinder/sphere),
# at the classic corpus positions (0.12,0.12)/(0.17,0.06) -- the same layout round_a/
# colour_a/etc. use -- with an a/b position swap each, so a correct pick cannot be
# explained by a position bias in the grounder or the capture.
#
# Unlike Phase 1's single-object scenes, this is the full-pipeline question: can
# clip+depth, scored with the expanded SPAWNABLE_SHAPES vocabulary, actually ground an
# instruction naming the new shape, *and* does adding that shape to the vocabulary cost
# anything on an instruction naming the shape that was already there. phase3_pipeline.py
# is what answers that from these captures; this script only gets the scenes down.
#
# Same sequencing and cleanup as capture_phase1.sh, for the same reasons (see its own
# comments): go_look as its own confirmed-finished step before grounded_detect ever
# subscribes to a frame, and a full process/SHM sweep between scenes so load doesn't climb
# across the batch the way it did the first time that script ran.
set -o pipefail
cd "$(dirname "$0")/.."
source install/setup.bash
OUT=experiments/scenes_phase3
mkdir -p "$OUT"

cleanup() {
  pkill -INT -f "ros2 launch" >/dev/null 2>&1
  sleep 3
  pkill -9 -f "ros2 launch" >/dev/null 2>&1
  pkill -9 -f gzserver >/dev/null 2>&1
  pkill -9 -f gzclient >/dev/null 2>&1
  pkill -9 -f "mycobot_280_gazebo/lib" >/dev/null 2>&1
  pkill -9 -f robot_state_publisher >/dev/null 2>&1
  pkill -9 -f spawn_entity >/dev/null 2>&1
  sleep 1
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
      scene:="$scene" > "/tmp/phase3_launch_$name.log" 2>&1 &
  sleep 18
  if ! timeout 25 ros2 run mycobot_280_gazebo go_look > "/tmp/phase3_look_$name.log" 2>&1; then
    echo "   LOOK FAILED -- see /tmp/phase3_look_$name.log"
    return
  fi
  timeout 20 ros2 run mycobot_280_gazebo grounded_detect --ros-args \
      -p grounder:=hsv -p instruction:="the red cube" \
      -p save_crops:="$dir" > "/tmp/phase3_detect_$name.log" 2>&1
  if [ -f "$dir/scene.json" ]; then
    n=$(python3 -c "import json; print(len(json.load(open('$dir/scene.json'))['candidates']))")
    echo "   saved ($n candidates)"
  else
    echo "   FAILED -- see /tmp/phase3_detect_$name.log"
  fi
}

POS_A="0.12,0.12"
POS_B="0.17,0.06"

capture "cone_vs_cylinder_a"  "red cone 0.025 @$POS_A; red cylinder 0.025 @$POS_B"
capture "cone_vs_cylinder_b"  "red cylinder 0.025 @$POS_A; red cone 0.025 @$POS_B"
capture "cone_vs_sphere_a"    "red cone 0.025 @$POS_A; red sphere 0.025 @$POS_B"
capture "cone_vs_sphere_b"    "red sphere 0.025 @$POS_A; red cone 0.025 @$POS_B"
capture "prism_vs_box_a"      "red prism 0.025 @$POS_A; red box 0.025 @$POS_B"
capture "prism_vs_box_b"      "red box 0.025 @$POS_A; red prism 0.025 @$POS_B"
