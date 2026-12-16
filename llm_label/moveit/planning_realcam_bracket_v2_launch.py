"""planning_realcam_bracket_v2_launch.py — ＝planning_realcam_bracket_launch.py，只把 SRDF 換成 ur5e_2f140_realcam_bracket_v2.srdf（§17.6）。★ 新檔 2026-12-15。
原說明：planning_realcam_bracket_launch.py — 回 HOME／拍照路徑用（2026-12-15，SPEC_R7_one_command.md §17.3）。★ 新檔。＝planning_realcam_f1214b_nodup_launch.py，只換：robot_description＝ur5e_2f140_realcam_f1214b_bracket.urdf.xacro（實機相機＋支架包絡）、SRDF＝ur5e_2f140_realcam_bracket.srdf。
原說明：planning_realcam_f1214b_nodup_launch.py — 同 planning_realcam_f1210h_nodup_launch.py，唯一差別讀 ur5e_2f140_realcam_f1214b_nodup.urdf.xacro（f1214b X＋桌面 z 0.277 cm）。
原說明：planning_realcam_f1210h_nodup_launch.py — 同 planning_realcam_nodup_launch.py，唯一差別讀 ur5e_2f140_realcam_f1210h_nodup.urdf.xacro（f1210h X＋桌面 z 1.553 cm）。
原說明：planning_realcam_nodup_launch.py — 同 planning_camfix_nodup_launch.py，唯一差別 robot_description 改讀 ur5e_2f140_realcam_nodup.urdf.xacro（實機 D435 mount，R5-2 2026-12-10）。
原說明：planning_camfix_nodup_launch.py — 同 planning_camfix_launch.py，唯一差別 robot_description 改讀 ur5e_2f140_camfix_nodup.urdf.xacro（刪除重複的 world_joint，2026-11-08）。
原說明：planning_camfix_launch.py — 與主線 ur5e_2f140_planning/launch/planning_bridge_launch.py 相同，
唯一差別：robot_description 改用 arm worktree 的 llm_label/moveit/ur5e_2f140_camfix.urdf.xacro（只修正 camera_mount）。
SRDF、kinematics、joint_limits、OMPL 設定與 planning_bridge 節點皆沿用主線 ros2_ws（只讀，不修改）。
用法：source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash
      ros2 launch /home/cho/webots_program_arm/llm_label/moveit/planning_camfix_launch.py
"""
import os
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder

XACRO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ur5e_2f140_realcam_f1214b_bracket.urdf.xacro")
SRDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ur5e_2f140_realcam_bracket_v2.srdf")


def generate_launch_description():
    moveit_config = (
        MoveItConfigsBuilder("ur5e_2f140", package_name="ur5e_2f140_planning")
        .robot_description(file_path=XACRO)
        .robot_description_semantic(file_path=SRDF)
        .robot_description_kinematics(file_path="config/kinematics.yaml")
        .planning_pipelines(pipelines=["ompl"])
        .joint_limits(file_path="config/joint_limits.yaml")
        .to_moveit_configs()
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[moveit_config.robot_description],
    )

    joint_state_publisher = Node(
        package="joint_state_publisher",
        executable="joint_state_publisher",
        parameters=[moveit_config.robot_description],
    )

    # 可選：環境變數 LLM_COLLISION_DETECTOR（例 Bullet）設定 move_group 的 collision_detector；未設定＝MoveIt 預設（FCL）
    mg_params = [moveit_config.to_dict()]
    if os.environ.get("LLM_COLLISION_DETECTOR"):
        mg_params.append({"collision_detector": os.environ["LLM_COLLISION_DETECTOR"]})
    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=mg_params,
    )

    planning_bridge = Node(
        package="ur5e_2f140_planning",
        executable="planning_bridge",
        output="screen",
    )

    return LaunchDescription([
        robot_state_publisher,
        joint_state_publisher,
        move_group,
        planning_bridge,
    ])
