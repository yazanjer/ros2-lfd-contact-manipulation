"""Runs a trained behaviour-cloning policy as a ROS2 node at 20 Hz."""
import numpy as np, rclpy, torch
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import WrenchStamped, PointStamped
from std_msgs.msg import Float64MultiArray
from . import _common  # noqa: F401
from train_bc import mlp


class BCPolicy(Node):
    def __init__(self):
        super().__init__("bc_policy")
        ck = torch.load(self.declare_parameter("checkpoint", "runs/force_aware.pt").value, weights_only=False)
        self.mask, self.mu, self.sd = ck["mask"], ck["mu"], ck["sd"]
        self.net = mlp(len(self.mask), 2); self.net.load_state_dict(ck["net"]); self.net.eval()
        self.q = self.f = self.s = None
        self.create_subscription(JointState, "joint_states", lambda m: setattr(self, "q", np.r_[m.position, m.velocity]), 10)
        self.create_subscription(WrenchStamped, "tip_wrench", lambda m: setattr(self, "f", np.array([m.wrench.force.x, m.wrench.force.y, m.wrench.force.z])), 10)
        self.create_subscription(Float64MultiArray, "task_state", lambda m: setattr(self, "s", np.array(m.data)), 10)
        self.pub = self.create_publisher(PointStamped, "tip_target", 10)
        self.create_timer(0.05, self.tick)

    def tick(self):
        if self.q is None or self.f is None or self.s is None:
            return
        o = np.r_[self.q, self.s, self.f / 10.0].astype(np.float32)[self.mask]
        with torch.no_grad():
            d = self.net((torch.tensor(o) - self.mu) / self.sd).numpy() / 50
        m = PointStamped(); m.header.frame_id = "world"
        m.point.x, m.point.y = float(self.s[0] + d[0]), float(self.s[1] + d[1])
        self.pub.publish(m)


def main():
    rclpy.init(); n = BCPolicy()
    try:
        rclpy.spin(n)
    finally:
        n.destroy_node(); rclpy.shutdown()
