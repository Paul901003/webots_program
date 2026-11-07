#!/usr/bin/python3.12
"""rviz_traj_pub.py — 常駐子行程：把一段關節軌跡發布成 moveit_msgs/DisplayTrajectory（/display_planned_path），給 RViz 的 Trajectory 顯示即時播放。

用途：live_demo.py 即時展示（使用者 2026-11-04：要即時看 prompt、LLM 回應與模擬結果，不存路徑）。
協定：stdin 一行一個 JSON {"points":[[6 deg]...], "times":[s...]|null, "finger":rad, "attached":[att...]}；
  att 格式同 moveit_faithful_server（link 座標網格）；放在 trajectory_start.attached_collision_objects，RViz 播放時跟著夾爪。
  回 {"ok":true,"subscribers":n}；啟動印 "READY"。times 為 null（笛卡兒路徑沒有時間時）→ 每點 0.1 s。
需求：shell 已 source ROS2；frame "world"（= 手臂底座，同 faithful server）。
"""
import json
import math
import sys
from pathlib import Path

import rclpy
from builtin_interfaces.msg import Duration
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, DisplayTrajectory, RobotState, RobotTrajectory
from geometry_msgs.msg import Pose
from trajectory_msgs.msg import JointTrajectoryPoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from moveit_faithful_server import ARM, FINGER, mesh_msg   # noqa: E402

TOPIC = "/display_planned_path"
DT_DEFAULT = 0.1


def main():
    rclpy.init()
    n = rclpy.create_node("llm_label_rviz_traj_pub")
    pub = n.create_publisher(DisplayTrajectory, TOPIC, 10)
    print("READY", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
            rs = RobotState(); rs.is_diff = False
            rs.joint_state.name = ARM + [FINGER]
            rs.joint_state.position = [math.radians(v) for v in d["points"][0]] + [float(d.get("finger", 0.0))]
            for at in d.get("attached") or []:
                a = AttachedCollisionObject(); a.link_name = at["link"]; a.touch_links = list(at["touch_links"])
                co = CollisionObject(); co.id = at["id"]; co.header.frame_id = at["link"]; co.operation = CollisionObject.ADD
                co.meshes = [mesh_msg(at["vertices"], at["faces"])]; p = Pose(); p.orientation.w = 1.0; co.mesh_poses = [p]
                a.object = co; rs.attached_collision_objects.append(a)
            rt = RobotTrajectory(); rt.joint_trajectory.header.frame_id = "world"; rt.joint_trajectory.joint_names = list(ARM)
            times = d.get("times") or [i * DT_DEFAULT for i in range(len(d["points"]))]
            for q, t in zip(d["points"], times):
                pt = JointTrajectoryPoint(); pt.positions = [math.radians(v) for v in q]
                pt.time_from_start = Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
                rt.joint_trajectory.points.append(pt)
            msg = DisplayTrajectory(); msg.trajectory_start = rs; msg.trajectory = [rt]
            pub.publish(msg)
            rclpy.spin_once(n, timeout_sec=0.05)
            res = dict(ok=True, subscribers=pub.get_subscription_count())
        except Exception as e:                       # 回報給呼叫端（呼叫端 raise），不靜默
            res = dict(error=f"{type(e).__name__}: {e}")
        print(json.dumps(res), flush=True)
    n.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
