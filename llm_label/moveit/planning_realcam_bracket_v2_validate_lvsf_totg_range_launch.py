"""planning_realcam_bracket_v2_validate_lvsf_totg_range_launch.py — ＝planning_realcam_bracket_validate_lvsf_totg_range_launch.py，只把 SRDF 換成 ur5e_2f140_realcam_bracket_v2.srdf（§17.6）。★ 新檔 2026-12-15。
原說明：planning_realcam_bracket_validate_lvsf_totg_range_launch.py — 實機夾放規劃用（run_with_move_group_range 版）（2026-12-15，SPEC_R7_one_command.md §17.3）。★ 新檔。＝planning_camfix_nodup_validate_lvsf_totg_range_launch.py，只換：robot_description＝ur5e_2f140_realcam_f1214b_bracket.urdf.xacro（實機相機＋支架包絡）、SRDF＝ur5e_2f140_realcam_bracket.srdf。
原說明：planning_camfix_nodup_validate_lvsf_totg_range_launch.py — ＝planning_camfix_nodup_validate_lvsf_totg_launch.py，唯一差別：RRTConnect range 由環境變數 LLM_RRTC_RANGE（必填）設定
（原為 ompl_defaults.yaml 的 0.0 → OMPL 自動＝0.2×69.115＝13.8 rad；2026-12-07 測步長對繞路的影響）。★ 新檔。
以下為原說明：
planning_camfix_nodup_validate_lvsf_totg_launch.py — 同 planning_camfix_nodup_validate_lvsf_launch.py，另加 TOTG path_tolerance
（使用者 2026-11-15「好」）。兩個值都由環境變數設定（必填）：
  LLM_LVSF           ur5e_arm 的 longest_valid_segment_fraction（主線 0.005）。定案 3.6e-4：兩次碰撞檢查之間關節角變化加總 ≤ 3.6e-4×69.115＝0.0249 rad，
                     離關節軸 1.2 m 的點移動 ≤ 3 cm（1.2 m 為我取的最遠距離上限）。
  LLM_TOTG_PATH_TOL  ompl.totg.path_tolerance（moveit2 jazzy default_response_adapter_params.yaml 預設 0.1 rad）。定案 0.01 rad（1.2 m 處 ≤ 1.2 cm）。
  依據：moveit_tutorials ompl_interface_tutorial.rst（無連續碰撞檢查、間隔需依場景調整）；joint_model_group.cpp:451、462（間隔定義）。
以下為 lvsf 版原說明：
planning_camfix_nodup_validate_lvsf_launch.py — 同 planning_camfix_nodup_validate_launch.py，唯一差別：ur5e_arm 的
longest_valid_segment_fraction 由環境變數 LLM_LVSF（必填）設定（主線 ompl_planning.yaml 為 0.005）。TOTG 等其餘設定不變。
目的（使用者 2026-11-14「好」）：驗證 C 類 6 題是否因 RRT 碰撞檢查間隔太粗。依 moveit2 f11204b 原始碼：
  檢查間隔＝fraction × getMaximumExtent；extent＝各關節 (上限−下限) 加總（joint_model_group.cpp:451、revolute_joint_model.cpp:98），
  距離＝各關節 |Δq| 加總（joint_model_group.cpp:462）。本 URDF 關節範圍 5×4π＋2π＝69.115 rad → 0.005 時每 0.346 rad（關節角變化加總）才檢查一次。
以下為原說明：
planning_camfix_nodup_validate_launch.py — 同 planning_camfix_nodup_launch.py，唯一差別：OMPL response_adapters 加入
default_planning_response_adapters/ValidateSolution（接在 AddTimeOptimalParameterization 之後，2026-11-13 使用者「好」）。
原因：主線 ompl_planning.yaml 只有 AddTimeOptimalParameterization、DisplayMotionPath；MoveIt 官方範例
  （moveit_resources ros2 分支 panda／dual_arm_panda／fanuc 的 ompl_planning.yaml）皆為 TOTG → ValidateSolution → DisplayMotionPath。
  TOTG 每 resample_dt 0.1 s 重新取樣、允許偏離原路徑 path_tolerance 0.1 rad（moveit2 jazzy default_response_adapter_params.yaml），
  重新取樣後的點未再做碰撞檢查；stkb6_scene0409#0 兩個存檔路徑點經 /check_state_validity 判為碰撞（path_clearance_diag）。
  ValidateSolution 對最終路徑點做 isPathValid（validate_path.cpp:101），無效則回 INVALID_MOTION_PLAN。只影響 /plan_kinematic_path（RRT），不影響 /compute_cartesian_path。
原說明（planning_camfix_nodup_launch.py）：同 planning_camfix_launch.py，唯一差別 robot_description 改讀 ur5e_2f140_camfix_nodup.urdf.xacro（刪除重複的 world_joint，2026-11-08）。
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
    ra = list(moveit_config.planning_pipelines["ompl"]["response_adapters"])
    if ra != ["default_planning_response_adapters/AddTimeOptimalParameterization", "default_planning_response_adapters/DisplayMotionPath"]:
        raise RuntimeError(f"主線 response_adapters 與預期不同：{ra}")
    moveit_config.planning_pipelines["ompl"]["response_adapters"] = [ra[0], "default_planning_response_adapters/ValidateSolution", ra[1]]
    arm = moveit_config.planning_pipelines["ompl"]["ur5e_arm"]
    if arm.get("longest_valid_segment_fraction") != 0.005:
        raise RuntimeError(f"主線 longest_valid_segment_fraction 與預期不同：{arm.get('longest_valid_segment_fraction')}")
    arm["longest_valid_segment_fraction"] = float(os.environ["LLM_LVSF"])
    if "totg" in moveit_config.planning_pipelines["ompl"]:
        raise RuntimeError(f"主線已設定 totg：{moveit_config.planning_pipelines['ompl']['totg']}")
    moveit_config.planning_pipelines["ompl"]["totg"] = {"path_tolerance": float(os.environ["LLM_TOTG_PATH_TOL"])}
    rc = moveit_config.planning_pipelines["ompl"]["planner_configs"]["RRTConnect"]
    if rc != {"type": "geometric::RRTConnect", "range": 0.0}:
        raise RuntimeError(f"RRTConnect 預設設定與預期不同：{rc}")
    rc["range"] = float(os.environ["LLM_RRTC_RANGE"])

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
