"""Runs the MuJoCo pushing task and exposes it over ROS2 topics.

Publishes /joint_states (JointState), /tip_wrench (WrenchStamped, contact force
at the fingertip), /task_state (Float64MultiArray: tip, box, goal).
Subscribes /tip_target (PointStamped) as the Cartesian command.
"""
import numpy as np, rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import WrenchStamped, PointStamped
from std_msgs.msg import Float64MultiArray
from . import _common  # noqa: F401
from env import PushEnv


class SimBridge(Node):
    def __init__(self):
        super().__init__("sim_bridge")
        self.env = PushEnv(seed=self.declare_parameter("seed", 0).value)
        self.env.reset()
        self.target = self.env.tip()
        self.js = self.create_publisher(JointState, "joint_states", 10)
        self.wr = self.create_publisher(WrenchStamped, "tip_wrench", 10)
        self.st = self.create_publisher(Float64MultiArray, "task_state", 10)
        self.create_subscription(PointStamped, "tip_target", self.on_target, 10)
        self.create_timer(0.05, self.tick)  # 20 Hz = env control rate (25 x 2 ms)

    def on_target(self, msg):
        self.target = np.array([msg.point.x, msg.point.y])

    def tick(self):
        _, _, done, info = self.env.step(self.target)
        now = self.get_clock().now().to_msg()
        d = self.env.data
        self.js.publish(JointState(header=_hdr(now), name=["j1", "j2"],
                                   position=list(d.qpos[:2]), velocity=list(d.qvel[:2])))
        w = WrenchStamped(header=_hdr(now, "tip")); f = self.env.force()
        w.wrench.force.x, w.wrench.force.y, w.wrench.force.z = map(float, f)
        self.wr.publish(w)
        self.st.publish(Float64MultiArray(data=list(map(float, np.r_[self.env.tip(), self.env.box(), self.env.goal]))))
        if done:
            self.get_logger().info(f"episode end: success={info['success']} dist={info['dist']:.3f}")
            self.env.reset(); self.target = self.env.tip()


def _hdr(stamp, frame="world"):
    from std_msgs.msg import Header
    return Header(stamp=stamp, frame_id=frame)


def main():
    rclpy.init(); n = SimBridge()
    try:
        rclpy.spin(n)
    finally:
        n.destroy_node(); rclpy.shutdown()
