import os
import re
import subprocess
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = "mycobot_280_gazebo"

XML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def robot_description(context):
    """Run xacro and strip XML comments from the result.

    gazebo_ros2_control 0.4.10 hands the whole URDF to the controller_manager node as a
    `--param robot_description:=<xml>` override, which rcl parses as YAML. Any comment
    line starting with "- " then reads as a YAML sequence and the plugin aborts with
    "Couldn't parse parameter override rule". Dropping comments keeps the source file
    documented without tripping that parser.
    """
    pkg = get_package_share_directory(PKG)
    xacro_file = os.path.join(
        pkg, "urdf", "mycobot_280_m5_adaptive_gripper_gazebo.urdf.xacro"
    )
    # The arm's command interface has to match arm_control, and a plain YAML file
    # cannot take a launch substitution, so the file is written out per run.
    arm_control = LaunchConfiguration("arm_control").perform(context)
    arm_cmd = "velocity" if arm_control == "velocity" else "position"
    template = open(os.path.join(pkg, "config", "mycobot_280_controllers.yaml")).read()
    gripper_open_loop = LaunchConfiguration("gripper_open_loop_control").perform(context).lower()
    if gripper_open_loop not in ("true", "false"):
        raise ValueError("gripper_open_loop_control must be true or false")
    mimic = LaunchConfiguration("diagnostic_gripper_mimic").perform(context).lower() == "true"
    if gripper_open_loop == "false" or mimic:
        import yaml
        controller_config = yaml.safe_load(template)
        controller_config["gripper_trajectory_controller"]["ros__parameters"]["open_loop_control"] = gripper_open_loop == "true"
        if mimic:
            params = controller_config["gripper_trajectory_controller"]["ros__parameters"]
            params["joints"] = [n if n == "gripper_controller" else n + "_mimic" for n in params["joints"]]
        template = yaml.safe_dump(controller_config, sort_keys=False)
    generated = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", prefix="mycobot_controllers_", delete=False
    )
    generated.write(template.replace("__ARM_CMD__", arm_cmd))
    generated.close()
    controllers_file = generated.name

    passthrough = [
        "diagnostic_gripper_mimic", "gripper_control", "grip_kp", "grip_ki", "grip_kd",
        "grip_damping", "grip_effort", "contact_min_depth", "contact_mu",
        "camera", "camera_fov", "camera_rate", "depth", "camera_x", "camera_tilt",
        "camera_pitch", "camera_mount", "camera_xyz", "camera_rpy",
        "arm_control", "arm_kp", "arm_ki", "arm_kd",
    ]
    urdf = subprocess.check_output(
        [
            "xacro",
            xacro_file,
            f"controllers_file:={controllers_file}",
            *(f"{a}:={LaunchConfiguration(a).perform(context)}" for a in passthrough),
        ],
        text=True,
    )
    if LaunchConfiguration("gripper_control").perform(context) == "position_pid" and arm_control == "position":
        # 0.4.10 selects POSITION_PID per GazeboSystem, not per joint.
        # Isolate the gripper so the arm retains its original position path.
        import copy
        import xml.etree.ElementTree as ET
        root = ET.fromstring(urdf)
        system = root.find("ros2_control")
        grip = ET.Element("ros2_control", name="GripperDiagnosticSystem", type="system")
        grip.append(copy.deepcopy(system.find("hardware")))
        for joint in list(system.findall("joint")):
            if "gripper" in joint.get("name", ""):
                system.remove(joint)
                grip.append(joint)
        assert len(grip.findall("joint")) == 6
        root.append(grip)
        urdf = ET.tostring(root, encoding="unicode")
    return XML_COMMENT.sub("", urdf)


def grasp_mode_note(context):
    """Say what the friction path costs, whenever it is selected.

    It does work -- 10 runs out of 10 on the default object -- but it is less accurate
    than attachment and it has a payload limit, and neither is visible from the launch
    line. See "Grasping" in the README for the measurements.
    """
    if LaunchConfiguration("attach_grasp").perform(context).lower() not in ("false", "0"):
        return []
    return [LogInfo(msg=(
        "attach_grasp is off: the object is held by contact friction, which is the "
        "physically honest path but places about 11-28 mm from the target rather than "
        "the 0-1 mm attachment manages, and holds to roughly 200 g on a 25 mm object. "
        "Needs gripper_control:=effort and arm_control:=velocity to work at all."))]


def launch_setup(context, *args, **kwargs):
    pkg = get_package_share_directory(PKG)

    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[
            {"robot_description": robot_description(context), "use_sim_time": True}
        ],
    )

    spawn_entity = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        output="screen",
        arguments=["-topic", "robot_description", "-entity", "mycobot_280"],
    )

    observer_camera = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        output="screen",
        condition=IfCondition(LaunchConfiguration("observer_camera")),
        arguments=["-file", os.path.join(pkg, "config", "observer_camera.sdf"),
                   "-entity", "observer_camera"],
    )

    # The objects are generated rather than baked into the world, so that size, the
    # gripper's closing angle and grasp_attach's threshold all follow one argument.
    from mycobot_280_gazebo.object_sdf import COLOURS, object_sdf, parse_scene, spawn_height

    size = float(LaunchConfiguration("object_size").perform(context))
    colour = LaunchConfiguration("object_color").perform(context)
    if colour not in COLOURS:
        raise RuntimeError(f"object_color must be one of {sorted(COLOURS)}, got {colour!r}")

    # A scene, when given, replaces the single object entirely. The one-object arguments
    # stay the default path: every existing probe and every earlier measurement was taken
    # through them, and a scene that quietly rewrote them would invalidate the lot.
    scene = LaunchConfiguration("scene").perform(context).strip()
    if scene:
        objects = parse_scene(scene)
    else:
        where = [float(v) for v in
                 LaunchConfiguration("object_at").perform(context)
                 .strip("[]").replace(",", " ").split()]
        objects = [{"name": "cube", "colour": colour, "shape": "box",
                    "size": size, "x": where[0], "y": where[1]}]
        # An optional second object, to see what a detector does when the scene has more
        # than the one thing it was built around.
        distractor_at = (LaunchConfiguration("distractor_at")
                         .perform(context).strip("[]").strip())
        if distractor_at:
            d_where = [float(v) for v in distractor_at.replace(",", " ").split()]
            d_colour = LaunchConfiguration("distractor_color").perform(context)
            if d_colour not in COLOURS:
                raise RuntimeError(f"distractor_color must be one of {sorted(COLOURS)}")
            objects.append({
                "name": "cube2", "colour": d_colour, "shape": "box",
                "size": float(LaunchConfiguration("distractor_size").perform(context)),
                "x": d_where[0], "y": d_where[1]})

    density = float(LaunchConfiguration("object_density").perform(context))
    friction = float(LaunchConfiguration("contact_mu").perform(context))
    spawns = []
    for obj in objects:
        sdf = tempfile.NamedTemporaryFile(
            mode="w", suffix=".sdf", prefix=f"mycobot_{obj['name']}_", delete=False)
        sdf.write(object_sdf(obj["size"], shape=obj["shape"], name=obj["name"],
                             density=density, friction=friction, colour=obj["colour"]))
        sdf.close()
        spawns.append(Node(
            package="gazebo_ros", executable="spawn_entity.py", output="screen",
            arguments=["-file", sdf.name, "-entity", obj["name"],
                       "-x", f"{obj['x']:.4f}", "-y", f"{obj['y']:.4f}",
                       "-z", f"{spawn_height(obj['shape'], obj['size']):.4f}"]))
    # The first object is what the controller chain is sequenced off, as the single cube
    # used to be; the rest come up alongside it.
    spawn_object, extra = spawns[0], spawns[1:]

    def spawner(name):
        return Node(
            package="controller_manager",
            executable="spawner",
            output="screen",
            arguments=[name, "--controller-manager", "/controller_manager"],
        )

    jsb = spawner("joint_state_broadcaster")
    arm = spawner("arm_controller")
    # Effort control claims the same joints, so only one of the two may be active.
    effort_mode = LaunchConfiguration("gripper_control").perform(context) == "effort"
    gripper = spawner(
        "gripper_effort_controller" if effort_mode else "gripper_trajectory_controller"
    )

    # Effort control has no notion of the linkage, so the six joints have to be servoed
    # together for as long as the simulator is up -- not just while something is
    # commanding the gripper. See GripCoupler for what happens when this stops.
    coupler = Node(
        package=PKG,
        executable="gripper_coupler",
        output="screen",
        parameters=[{
            "follow_kd": float(LaunchConfiguration("follow_kd").perform(context)),
            "damped_joint": LaunchConfiguration("damped_joint").perform(context),
            "drive_both_chains": LaunchConfiguration("drive_both_chains")
            .perform(context).lower() in ("true", "1"),
            "use_sim_time": LaunchConfiguration("coupler_sim_time").perform(context)
            .lower() in ("true", "1"),
        }],
    )

    # Turns the camera image into a position. Only useful with the camera on, and only
    # actually consumed when demo_motion runs with pick_source:=camera -- otherwise it
    # publishes /detected_object for anyone watching and nothing depends on it.
    pick_source = LaunchConfiguration("pick_source").perform(context)

    # The detector's colour comes from the same table the object was painted from, so the
    # two cannot be set to different things by accident. A mismatch would not raise
    # anything: the detector would simply never see the object.
    _, band1, band2 = COLOURS[colour]
    # Which detector runs is named source by source, never as "everything except X". The
    # exclusion form was written once here and broke silently the moment a third source
    # was added, because the new one fell into the branch meant for the old one.
    if pick_source == "grounded":
        detect_exe = "grounded_detect"
        detect_params = {
            "instruction": LaunchConfiguration("instruction").perform(context),
            "grounder": LaunchConfiguration("grounder").perform(context),
            "ground_threshold": float(
                LaunchConfiguration("ground_threshold").perform(context)),
            "save_crops": LaunchConfiguration("save_crops").perform(context),
        }
    elif pick_source == "tabletop":
        detect_exe = "tabletop_detect"
        # It takes neither colour nor size: not knowing them is the whole point of it.
        detect_params = {}
    else:
        detect_exe = "object_detect"
        detect_params = {
            "object_size": size,
            "hsv1_lo": band1[0], "hsv1_hi": band1[1],
            # A band whose low hue is above its high hue is ignored, which is how a colour
            # that does not wrap around hue 0 switches the second one off.
            "hsv2_lo": band2[0] if band2 else [255, 0, 0],
            "hsv2_hi": band2[1] if band2 else [0, 0, 0],
        }
    detect = Node(package=PKG, executable=detect_exe, output="screen",
                  parameters=[detect_params])
    want_camera = LaunchConfiguration("camera").perform(context).lower() in ("true", "1")
    want_detect = (want_camera and LaunchConfiguration("detect")
                   .perform(context).lower() in ("true", "1"))

    # Models what the real gripper's firmware does: hold the object once closed on it.
    # See mycobot_280_gazebo/grasp_attach.py for what this does and does not simulate.
    grasp_attach = Node(
        package=PKG,
        executable="grasp_attach",
        output="screen",
        condition=IfCondition(LaunchConfiguration("attach_grasp")),
        # Every object in the scene, because which one gets picked up is decided by the
        # grounder while the simulator is already running.
        parameters=[{"objects": [o["name"] for o in objects],
                     "sizes": [o["size"] for o in objects]}],
    )

    go_home = Node(
        package=PKG,
        executable="go_home",
        output="screen",
        condition=IfCondition(LaunchConfiguration("home_on_start")),
    )

    # Optional, but when it does run it inherits object_size from here, so the arm and
    # the object cannot disagree about how big the thing is.
    demo = Node(
        package=PKG,
        executable="demo_motion",
        output="screen",
        condition=IfCondition(LaunchConfiguration("demo")),
        # With pick_source gazebo the object's position is the source of truth: the arm
        # is told to pick up wherever it was actually put, rather than the two being set
        # separately and drifting apart. With pick_source camera the pick has to be left
        # out entirely -- demo_motion only consults the camera when it has no pick, so
        # passing one here silently disables the whole detection path, which is exactly
        # what it did until this was noticed.
        parameters=[{"object_size": size,
                     "pick_source": pick_source,
                     # A camera on the base already sees the table; one carried on the arm
                     # needs the arm posed first, or it is looking at the sky.
                     "look_first": LaunchConfiguration("camera_mount")
                     .perform(context) not in ("g_base",),
                     "look_point": [float(v) for v in
                                    LaunchConfiguration("look_point").perform(context)
                                    .strip("[]").replace(",", " ").split()],
                     "ground_clearance": float(
                         LaunchConfiguration("ground_clearance").perform(context)),
                     "approach_height": float(
                         LaunchConfiguration("approach_height").perform(context)),
                     "carry_height": float(
                         LaunchConfiguration("carry_height").perform(context)),
                     "retreat_height": float(
                         LaunchConfiguration("retreat_height").perform(context)),
                     "release_gap": float(
                         LaunchConfiguration("release_gap").perform(context)),
                     # Only the gazebo source gets a pick. Every other source has to
                     # work it out for itself, and demo_motion only consults a detector
                     # when it has no pick -- so passing one here disables detection
                     # silently. Written as "gazebo only" rather than a list of the
                     # sources to exclude, because the list form was already wrong once:
                     # it named camera, and adding tabletop quietly bypassed it again.
                     **({"pick": [objects[0]["x"], objects[0]["y"]]}
                        if pick_source == "gazebo" else {}),
                     "place": [float(v) for v in
                               LaunchConfiguration("place_at").perform(context)
                               .strip("[]").replace(",", " ").split()]}],
    )

    # rqt windows. Both are held back unless the Gazebo GUI is up: the measurement
    # scripts all run gui:=false, and a window opening there would be noise at best and
    # a blocked run at worst on a headless machine.
    want_gui = LaunchConfiguration("gui").perform(context).lower() in ("true", "1")
    show_image = (want_gui
                  and LaunchConfiguration("rqt").perform(context).lower() in ("true", "1")
                  and LaunchConfiguration("camera").perform(context).lower() in ("true", "1"))
    image_view = Node(
        package="rqt_image_view",
        executable="rqt_image_view",
        output="screen",
        arguments=["/camera/hand_camera/image_raw"],
    )
    show_sliders = (want_gui and LaunchConfiguration("rqt_sliders")
                    .perform(context).lower() in ("true", "1"))
    sliders = Node(
        package="rqt_joint_trajectory_controller",
        executable="rqt_joint_trajectory_controller",
        output="screen",
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        output="screen",
        condition=IfCondition(LaunchConfiguration("rviz")),
        arguments=["-d", os.path.join(pkg, "config", "mycobot_gazebo.rviz")],
        parameters=[{"use_sim_time": True}],
    )

    return grasp_mode_note(context) + [
        rsp,
        spawn_entity,
        observer_camera,
        spawn_object,
        *extra,
        # The controller_manager only exists once the model is inside Gazebo, so the
        # spawners are chained off the spawn / previous spawner exiting.
        RegisterEventHandler(OnProcessExit(target_action=spawn_entity, on_exit=[jsb])),
        RegisterEventHandler(OnProcessExit(target_action=jsb, on_exit=[arm])),
        RegisterEventHandler(
            OnProcessExit(
                target_action=arm, on_exit=[gripper] + ([coupler] if effort_mode else [])
            )
        ),
        # Undo the gravity sag that happens between spawn and controller activation,
        # then run the demo if it was asked for.
        RegisterEventHandler(
            OnProcessExit(target_action=gripper, on_exit=[go_home])
        ),
        RegisterEventHandler(OnProcessExit(target_action=go_home, on_exit=[demo])),
        grasp_attach,
        rviz,
    ] + ([detect] if want_detect else []) + ([image_view] if show_image else []) + ([sliders] if show_sliders else [])


def generate_launch_description():
    pkg = get_package_share_directory(PKG)
    # The meshes are referenced as package://mycobot_description/... which sdformat
    # rewrites to model://mycobot_description/...; that only resolves if the directory
    # *containing* the package share dir is on GAZEBO_MODEL_PATH.
    description_share = get_package_share_directory("mycobot_description")
    model_path = os.path.dirname(description_share)

    args = [
        DeclareLaunchArgument("gazebo_params_file", default_value="",
                              description="Optional Gazebo ROS parameters (e.g. clock publish_rate)"),
        DeclareLaunchArgument(
            "world",
            default_value=os.path.join(pkg, "worlds", "mycobot_pick.world"),
            description="Gazebo world to load",
        ),
        DeclareLaunchArgument(
            "gui", default_value="true", description="Run the Gazebo client GUI"
        ),
        DeclareLaunchArgument(
            "observer_camera", default_value="false",
            description="Spawn a fixed recording camera on /observer/overview/image_raw; works with gui:=false",
        ),
        DeclareLaunchArgument(
            "rviz", default_value="false", description="Also start RViz2"
        ),
        DeclareLaunchArgument(
            "rqt",
            default_value="true",
            description="Open rqt_image_view on the hand camera. Ignored unless both "
            "gui and camera are on",
        ),
        DeclareLaunchArgument(
            "rqt_sliders",
            default_value="false",
            description="Open rqt_joint_trajectory_controller. Needs "
            "gripper_control:=position for the gripper to appear in it, since the effort "
            "controller is not a trajectory controller. Ignored unless gui is on",
        ),
        DeclareLaunchArgument(
            "demo",
            default_value="false",
            description="Run demo_motion once the arm is homed, with the same "
            "object_size as the object itself",
        ),
        DeclareLaunchArgument(
            "object_at",
            default_value="[0.18, 0.0]",
            description="Where to put the object, metres. The demo picks up from here",
        ),
        DeclareLaunchArgument(
            "place_at",
            default_value="[0.05, 0.17]",
            description="Where the demo puts the object down, metres",
        ),
        DeclareLaunchArgument(
            "object_size",
            default_value="0.025",
            description="Side length of the graspable cube, metres. Drives the object "
            "itself, the gripper's closing angle and the grasp detection together",
        ),
        DeclareLaunchArgument(
            "attach_grasp",
            default_value="true",
            description="Hold a grasped object by pinning it to the gripper frame. "
            "Models what the real gripper's firmware does, and places to within 1 mm. "
            "Set false to hold by contact friction instead, which is real physics but "
            "less accurate and payload limited; see Grasping in the README",
        ),
        DeclareLaunchArgument(
            "home_on_start",
            default_value="true",
            description="Move to the home pose once the controllers are up",
        ),
        DeclareLaunchArgument(
            "gripper_control",
            default_value="position",
            description="'effort' commands grip torque directly, which is the only way "
            "the pads exert real force on an object; 'position' drives the fingers "
            "kinematically, which is exact and is what rqt_joint_trajectory_controller "
            "can drive, but cannot grip; 'position_pid' does not track reliably here",
        ),
        DeclareLaunchArgument("gripper_open_loop_control", default_value="true",
                              description="Diagnostic override for gripper trajectory controller only"),
        DeclareLaunchArgument("diagnostic_gripper_mimic", default_value="false", description="Diagnostic software command coupling; not a mechanical constraint"),
        # Finger PID tuning, only meaningful with gripper_control:=position_pid.
        DeclareLaunchArgument("grip_kp", default_value="0.05"),
        DeclareLaunchArgument("grip_ki", default_value="0.0"),
        DeclareLaunchArgument("grip_kd", default_value="0.002"),
        DeclareLaunchArgument("grip_damping", default_value="0.001"),
        DeclareLaunchArgument("grip_effort", default_value="0.5"),
        DeclareLaunchArgument("contact_min_depth", default_value="0.0"),
        DeclareLaunchArgument(
            "camera",
            default_value="true",
            description="Mount a camera where the real 280's camera_flange goes, looking "
            "the way the fingers point",
        ),
        DeclareLaunchArgument(
            "camera_fov",
            default_value="1.2",
            description="Horizontal field of view, radians. At the look pose the camera "
            "sits ~285 mm up, so 1.2 covers about 390 mm of ground",
        ),
        DeclareLaunchArgument("camera_rate", default_value="15.0"),
        DeclareLaunchArgument(
            "depth",
            default_value="true",
            description="Also publish a depth image and point cloud from the same link. "
            "This is what tabletop detection uses to find an object without assuming its "
            "colour or size",
        ),
        DeclareLaunchArgument(
            "detect",
            default_value="true",
            description="Run object_detect, which turns the camera image into a position "
            "on /detected_object. Ignored unless camera is on",
        ),
        DeclareLaunchArgument(
            "look_point",
            default_value="[0.115, 0.085, 0.20]",
            description="Tool point the arm goes to before detecting, when the camera is "
            "carried on the arm. From the default the camera sees a circle of about "
            "180 mm radius centred near (0.14, 0.12); the height cannot go much above "
            "0.20 or the IK stops reaching",
        ),
        DeclareLaunchArgument(
            "pick_source",
            default_value="gazebo",
            description="Where demo_motion gets the object's position: 'gazebo' reads it "
            "from the simulator, 'camera' uses object_detect (colour, known size), "
            "'tabletop' uses tabletop_detect (depth; no colour or size assumed, and the "
            "measured width replaces object_size), 'grounded' uses grounded_detect, "
            "which proposes the same depth candidates and then picks the one the "
            "instruction names",
        ),
        DeclareLaunchArgument(
            "scene",
            default_value="",
            description="The whole scene as one string, replacing object_at/_color/_size "
            "and distractor_*: '<colour> <shape> <size> @<x>,<y>' per object, separated "
            "by semicolons, e.g. 'red cube 0.025 @0.12,0.12; blue cylinder 0.025 "
            "@0.17,0.06'. Shapes are cube/box/block, cylinder/can/tube, "
            "sphere/ball/marble. Objects are named obj0, obj1, ... in order",
        ),
        DeclareLaunchArgument(
            "instruction",
            default_value="the red cube",
            description="What to pick up, in words, when pick_source is 'grounded'. "
            "English; Korean colour and shape words are mapped first",
        ),
        DeclareLaunchArgument(
            "grounder",
            default_value="hsv",
            description="How the instruction is matched to a candidate: 'hsv' is the "
            "colour-rule baseline and needs nothing installed, 'clip' and 'clip-large' "
            "score crops against captions, 'owlv2' detects from the text directly",
        ),
        DeclareLaunchArgument(
            "ground_threshold",
            default_value="0.3",
            description="Score a candidate must reach to be picked at all. Below it "
            "nothing is grasped, which is the intended answer when the instruction names "
            "something that is not on the table",
        ),
        DeclareLaunchArgument(
            "save_crops",
            default_value="",
            description="Directory to write the first frame's candidate crops and a "
            "boxed overview into. Empty writes nothing",
        ),
        DeclareLaunchArgument(
            "camera_mount",
            default_value="joint6_flange",
            description="Which link the camera rides on: any of g_base, joint2, joint3, "
            "joint4, joint5, joint6_flange, or 'flange' for the real 280's camera bracket. "
            "g_base does not follow the arm at all, joint2 follows the base yaw, joint3 "
            "also follows the shoulder, joint6_flange follows everything. camera_xyz and "
            "camera_rpy are relative to it and have to be recomputed per mount -- the "
            "values are in the README",
        ),
        DeclareLaunchArgument(
            "camera_xyz",
            default_value="0 -0.038 0.02",
            description="Camera position relative to camera_mount, metres",
        ),
        DeclareLaunchArgument(
            "camera_rpy",
            default_value="1.5707963267948966 -1.5708 0",
            description="Camera orientation relative to camera_mount. The default "
            "wrist view has a 90-degree counterclockwise image rotation about "
            "the viewing axis, with the camera position and viewing direction unchanged",
        ),
        DeclareLaunchArgument(
            "camera_x",
            default_value="0.032",
            description="Camera offset sideways along the bracket, metres",
        ),
        DeclareLaunchArgument(
            "camera_pitch",
            default_value="0.0",
            description="Swing the camera off the gripper's own axis, radians. Unlike "
            "camera_tilt this keeps it looking down at the table",
        ),
        DeclareLaunchArgument(
            "camera_tilt",
            default_value="0.0",
            description="Swing the camera away from the gripper, radians. The gripper is "
            "82 mm long and sits in front of the lens; without tilt it fills over half "
            "the frame and objects behind a finger are seen only in slivers",
        ),
        DeclareLaunchArgument("approach_height", default_value="0.09"),
        DeclareLaunchArgument(
            "carry_height",
            default_value="0.14",
            description="How high the object is carried. The binding constraint on how "
            "far out an object can be picked from: at 0.14 the lift stops working past a "
            "radius of 245 mm",
        ),
        DeclareLaunchArgument(
            "retreat_height",
            default_value="0.12",
            description="How high the arm backs off after letting go. Only has to clear "
            "the object, and each extra centimetre costs workspace radius",
        ),
        DeclareLaunchArgument(
            "release_gap",
            default_value="0.004",
            description="How much wider than the object to open at the first stage of "
            "the release, metres. Too small and the pads scrape past the object as the "
            "arm lifts clear of it",
        ),
        DeclareLaunchArgument(
            "ground_clearance",
            default_value="0.004",
            description="How far the pads must clear the surface the object stands on, "
            "metres. Has to cover the arm's tracking error or the pads strike the ground "
            "during the close",
        ),
        DeclareLaunchArgument(
            "drive_both_chains",
            default_value="false",
            description="Close both fingers under grip torque rather than driving one and "
            "servoing the other. It does halve the 140-190 ms by which the driven finger "
            "reaches the object first, but that head start turned out not to be what "
            "tilts the object, and slip got worse -- so it is off by default",
        ),
        DeclareLaunchArgument(
            "coupler_sim_time",
            default_value="false",
            description="Run gripper_coupler's servo on the simulation clock rather than "
            "the wall clock, so its rate does not drop when the simulator runs slower "
            "than real time",
        ),
        DeclareLaunchArgument(
            "follow_kd",
            default_value="0.02",
            description="Damping on one follower joint's servo, against the 17 Hz limit "
            "cycle the linkage runs when it is pressed against something. Acts on the "
            "velocity error, so it does not fight the open/close transit",
        ),
        DeclareLaunchArgument(
            "damped_joint",
            default_value="gripper_base_to_gripper_right3",
            description="Which follower joint follow_kd applies to",
        ),
        DeclareLaunchArgument(
            "distractor_at",
            default_value="",
            description="Put a second object here as well, to test what happens when the "
            "scene holds more than one thing. Empty for none",
        ),
        DeclareLaunchArgument("distractor_color", default_value="blue"),
        DeclareLaunchArgument("distractor_size", default_value="0.025"),
        DeclareLaunchArgument(
            "object_color",
            default_value="red",
            description="Colour of the graspable object: red, green, blue or yellow. Sets "
            "both what the object is painted and what object_detect looks for, so the two "
            "cannot disagree",
        ),
        DeclareLaunchArgument(
            "object_density",
            default_value="1280.0",
            description="Density of the graspable cube, kg/m^3. Varies its mass with "
            "the geometry held fixed; 1280 is roughly solid plastic, and a 25 mm cube "
            "at that density weighs 20 g",
        ),
        DeclareLaunchArgument(
            "contact_mu",
            default_value="2.0",
            description="Coulomb friction on the pads and on the object. "
            "Applied to both, since ODE takes the pair",
        ),
        DeclareLaunchArgument(
            "arm_control",
            default_value="position",
            description="'velocity' drives the joints through their motors, so contact "
            "forces can act against them -- required to carry anything by friction, at "
            "about 12 mrad of tracking error; 'position' tracks to 0.1 mrad but "
            "teleports the links, so a friction grasp cannot hold; 'position_pid' does "
            "not track on this plugin version",
        ),
        DeclareLaunchArgument("arm_kp", default_value="200.0"),
        DeclareLaunchArgument("arm_ki", default_value="0.0"),
        DeclareLaunchArgument("arm_kd", default_value="2.0"),
    ]

    env = [
        SetEnvironmentVariable(
            "GAZEBO_MODEL_PATH",
            model_path + os.pathsep + os.environ.get("GAZEBO_MODEL_PATH", ""),
        ),
        # Everything this world needs is local. Left empty so a missing mesh fails
        # immediately instead of blocking startup on an online database lookup.
        SetEnvironmentVariable("GAZEBO_MODEL_DATABASE_URI", ""),
    ]

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("gazebo_ros"), "launch", "gazebo.launch.py"
            )
        ),
        launch_arguments={
            "world": LaunchConfiguration("world"),
            "gui": LaunchConfiguration("gui"),
            "verbose": "true",
            "params_file": LaunchConfiguration("gazebo_params_file"),
        }.items(),
    )

    return LaunchDescription(
        args + env + [SetEnvironmentVariable("P3_MIMIC_INTERFACES", LaunchConfiguration("diagnostic_gripper_mimic")), gazebo, OpaqueFunction(function=launch_setup)]
    )
