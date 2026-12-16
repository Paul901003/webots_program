"""e2e_webots_launch_real.py — ★ 新檔（2026-12-14，SPEC_R6b_session_real.md §4）：＝ e2e_webots_launch.py，只換世界 llm_label_e2e_ros2_real.wbt、物體 supervisor llm_label_e2e_sup_real。
原說明：e2e_webots_launch.py — e2e_single_session_20261209/SPEC.md（2026-12-09）。★ 新檔＝grasp_webots_launch.py 複本，差別：world＝llm_label_e2e_ros2.wbt、物體 supervisor＝llm_label_e2e_sup、
另加相機 WebotsController（robot_name=IntelRealsenseD455，e2e_d455_webots.urdf，發布 /camera/color/image_raw）。
原說明：grasp_webots_launch.py — 排查步驟 1（2026-11-11）：namespace ur5e、robot_state_publisher 給空描述＋set_robot_state_publisher（同官方）、只載入手臂控制器。
原說明：grasp_webots_launch.py — Webots 物理夾取測試：手臂與夾爪由 ROS2（webots_ros2_driver＋ros2_control）控制（使用者 2026-11-11「a」）。
照 webots_ros2_universal_robot 的 robot_world_launch.py＋robot_nodes_launch.py 寫法；世界為 worlds/llm_label_grasp_ros2.wbt（UR5e <extern>）。
用法：ROS_DOMAIN_ID=62 ros2 launch llm_label/ros2/grasp_webots_launch.py
"""
import os
import launch
from launch import LaunchDescription
from launch_ros.actions import Node
from webots_ros2_driver.webots_launcher import WebotsLauncher
from webots_ros2_driver.webots_controller import WebotsController

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def generate_launch_description():
    # 2026-11-11：載入 gripper_effort_plugin（WebotsController 自己占用 additional_env，故改設本程序環境，子程序繼承）
    os.environ["PYTHONPATH"] = HERE + ":" + os.environ.get("PYTHONPATH", "")
    webots = WebotsLauncher(world=os.path.join(REPO, "worlds", "llm_label_e2e_ros2_real.wbt"), mode="realtime", gui=os.environ.get("WEBOTS_GUI", "1") != "0",  # 2026-11-11：WEBOTS_GUI=0 → 最小化、不算圖（--minimize --no-rendering）
                            
                            ros2_supervisor=True)   # 由 Ros2Supervisor 發布 /clock（同官方 robot_world_launch.py；2026-11-11 缺此項 → /clock 無 → Switch controller timed out）
    driver = WebotsController(robot_name="UR5e", namespace="ur5e", parameters=[
        {"robot_description": os.path.join(HERE, "ur5e_2f140_webots.urdf")}, {"use_sim_time": True},
        os.path.join(HERE, "controllers.yaml")])
    cam = WebotsController(robot_name="IntelRealsenseD455", parameters=[
        {"robot_description": os.path.join(HERE, "e2e_d455_webots.urdf")}, {"use_sim_time": True}])
    with open(os.path.join(HERE, "ur5e_2f140_webots.urdf")) as f:
        urdf = f.read()
    # 不用 set_robot_state_publisher（會改用 Webots proto 匯出的 URDF，無 ros2_control 標籤；2026-11-11 實測「no 'ros2_control' tag found」）；
    # Jazzy controller_manager 從 /ur5e/robot_description topic 讀，故由 robot_state_publisher 發布完整 URDF。
    rsp = Node(package="robot_state_publisher", namespace="ur5e", executable="robot_state_publisher", output="screen",
               parameters=[{"robot_description": urdf}, {"use_sim_time": True}])
    sup = launch.actions.ExecuteProcess(   # 物體 Supervisor（LABSUP <extern>）；輸出進 launch log 便於檢查
        cmd=["/usr/local/webots/webots-controller", "--robot-name=LABSUP", "--protocol=ipc", "--port=1234",
             os.path.join(REPO, "controllers", "llm_label_e2e_sup_real", "llm_label_e2e_sup_real.py")], output="screen")
    sp = lambda name: Node(package="controller_manager", executable="spawner", output="screen",
                           arguments=[name, "-c", "ur5e/controller_manager", "--controller-manager-timeout", "100"])
    return LaunchDescription([
        webots, webots._supervisor, sup, rsp, driver, cam, sp("joint_state_broadcaster"), sp("arm_controller"), sp("gripper_controller"),
        launch.actions.RegisterEventHandler(event_handler=launch.event_handlers.OnProcessExit(
            target_action=webots, on_exit=[launch.actions.EmitEvent(event=launch.events.Shutdown())])),
    ])
