"""Records synchronised (observation, commanded action) pairs from ROS2 topics.

Any teleoperation source that publishes /tip_target (spacemouse, VR, scripted
expert) can be recorded. Saves an .npz on shutdown for train_bc.py.
"""
import numpy as np, rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import WrenchStamped, PointStamped
from std_msgs.msg import Float64MultiArray


class DemoRecorder(Node):
    def __init__(self):
        super().__init__("demo_recorder")
        self.out = self.declare_parameter("out", "demos.npz").value
        self.q = self.f = self.s = None; self.O, self.A = [], []
        self.create_subscription(JointState, "joint_states", lambda m: setattr(self, "q", np.r_[m.position, m.velocity]), 10)
        self.create_subscription(WrenchStamped, "tip_wrench", lambda m: setattr(self, "f", np.array([m.wrench.force.x, m.wrench.force.y, m.wrench.force.z])), 10)
        self.create_subscription(Float64MultiArray, "task_state", lambda m: setattr(self, "s", np.array(m.data)), 10)
        self.create_subscription(PointStamped, "tip_target", self.on_action, 10)

    def on_action(self, m):
        if self.q is None or self.f is None or self.s is None:
            return
        self.O.append(np.r_[self.q, self.s, self.f / 10.0]); self.A.append(np.array([m.point.x, m.point.y]) - self.s[:2])

    def save(self):
        np.savez(self.out, obs=np.array(self.O, np.float32), act=np.array(self.A, np.float32))
        self.get_logger().info(f"saved {len(self.O)} samples to {self.out}")


def main():
    rclpy.init(); n = DemoRecorder()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.save(); n.destroy_node(); rclpy.shutdown()
