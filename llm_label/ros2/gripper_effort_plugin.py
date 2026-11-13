"""gripper_effort_plugin.py — webots_ros2_driver Python plugin：夾爪力度感測（使用者 2026-11-11「夾要夾到夾緊才能抬起 這就是我說的要力度感測」「好」）。
原因：webots_ros2_control 的 Ros2ControlSystem 只提供 position/velocity/acceleration state interface，沒有 effort
  （~/webots_ws/webots_ros2/webots_ros2_control/src/Ros2ControlSystem.cpp 117–121 行），ROS2 讀不到夾爪出力。
做法：同官方範例 webots_ros2_tests/plugin_test.py 的 plugin 介面（init(webots_node, properties)／step()）。
  發布 /ur5e/gripper_effort（std_msgs/Float64MultiArray），每個模擬步一筆：
    [sim_time_s, 左角度, 右角度, 左馬達力矩, 右馬達力矩, 左指墊法向力 N, 右指墊法向力 N, 目前可用力矩上限 N·m]
  - 馬達力矩：Motor.enableTorqueFeedback／getTorqueFeedback（N·m）。
  - 指墊力：proto 有 "left/right inner finger pad" TouchSensor 才讀，否則 NaN。⚠ 現行 Robotiq2f140GripperF.proto 已移除該感測器（2026-11-11
    校正數據不可用，見 experiments/sayplan_nl_20261111/grasp_force_calib.json），故恆為 NaN；欄位保留只為格式不變。
  訂閱 /ur5e/gripper_torque_limit（std_msgs/Float64）：Motor.setAvailableTorque 設兩指可用力矩（≤ proto maxTorque）；
    初始值＝plugin 參數 torque（URDF <plugin> 屬性），未給則不設（沿用 proto maxTorque）。控制仍由 ros2_control gripper_controller。
載入：ur5e_2f140_webots.urdf 的 <webots><plugin type="gripper_effort_plugin.GripperEffort"/>；launch 以 PYTHONPATH 指向本資料夾。
"""
import math

import rclpy
from std_msgs.msg import Float64, Float64MultiArray

FINGERS = ["ROBOTIQ 2F-140 Gripper::left finger joint", "ROBOTIQ 2F-140 Gripper::right finger joint"]
SENSORS = ["ROBOTIQ 2F-140 Gripper left finger joint sensor", "ROBOTIQ 2F-140 Gripper right finger joint sensor"]
PADS = ["left inner finger pad", "right inner finger pad"]


class GripperEffort:
    def init(self, webots_node, properties):
        self.robot = webots_node.robot
        ts = int(self.robot.getBasicTimeStep())
        self.motors = [self.robot.getDevice(n) for n in FINGERS]
        self.sensors = [self.robot.getDevice(n) for n in SENSORS]
        if any(d is None for d in self.motors + self.sensors):
            raise RuntimeError(f"找不到夾爪裝置：{FINGERS + SENSORS}")
        self.pads = [self.robot.getDevice(n) for n in PADS]
        for m in self.motors:
            m.enableTorqueFeedback(ts)
        for s in self.sensors + [p for p in self.pads if p is not None]:
            s.enable(ts)
        self.limit = float("nan")
        if "torque" in properties:
            self.set_limit(float(properties["torque"]))
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("gripper_effort", namespace="ur5e")
        self.pub = self.node.create_publisher(Float64MultiArray, "gripper_effort", 50)
        self.node.create_subscription(Float64, "gripper_torque_limit", lambda m: self.set_limit(m.data), 10)

    def set_limit(self, t):
        mx = min(m.getMaxTorque() for m in self.motors)
        if not 0 < t <= mx:
            raise RuntimeError(f"可用力矩 {t} 超出 (0, {mx}]")
        for m in self.motors:
            m.setAvailableTorque(t)
        self.limit = t

    def step(self):
        m = Float64MultiArray()
        m.data = ([float(self.robot.getTime())] + [float(s.getValue()) for s in self.sensors]
                  + [float(x.getTorqueFeedback()) for x in self.motors]
                  + [float(p.getValue()) if p is not None else math.nan for p in self.pads] + [self.limit])
        self.pub.publish(m)
        rclpy.spin_once(self.node, timeout_sec=0)
