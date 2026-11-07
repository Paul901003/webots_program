"""live_rviz_launch.py — 開 RViz 看 llm_label/exec/live_demo.py 的即時執行（2026-11-04）。
robot_description / SRDF / kinematics 與 planning_camfix_nodup_launch.py 同一套（nodup URDF，2026-11-08 起）（MoveIt RViz plugin 需要這些參數），設定檔 live_demo.rviz。
用法：source /opt/ros/jazzy/setup.bash && source /home/cho/webots_program/ros2_ws/install/setup.bash && export ROS_DOMAIN_ID=59
      ros2 launch /home/cho/webots_program_arm/llm_label/moveit/live_rviz_launch.py
"""
import os
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder

HERE = os.path.dirname(os.path.abspath(__file__))


def generate_launch_description():
    mc = (MoveItConfigsBuilder("ur5e_2f140", package_name="ur5e_2f140_planning")
          .robot_description(file_path=os.path.join(HERE, "ur5e_2f140_camfix_nodup.urdf.xacro"))
          .robot_description_semantic(file_path="config/ur5e_2f140.srdf")
          .robot_description_kinematics(file_path="config/kinematics.yaml")
          .planning_pipelines(pipelines=["ompl"])
          .joint_limits(file_path="config/joint_limits.yaml")
          .to_moveit_configs())
    return LaunchDescription([Node(package="rviz2", executable="rviz2", output="screen",
                                   arguments=["-d", os.path.join(HERE, "live_demo.rviz")],
                                   parameters=[mc.robot_description, mc.robot_description_semantic, mc.robot_description_kinematics])])
