"""Planar contact-rich pushing task in MuJoCo.

A 2-DoF arm with a round fingertip must push a box along the table to a goal.
Observations combine proprioception, the box pose and the fingertip contact
force (from a MuJoCo force sensor), which is what the force-aware policy uses.
"""
import numpy as np
import mujoco

XML = """
<mujoco model="push">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="plane" size="1 1 0.1" rgba=".85 .85 .85 1" friction="0.6 0.005 0.0001"/>
    <body name="link1" pos="0 0 0.03">
      <joint name="j1" type="hinge" axis="0 0 1" damping="1.0" range="-3 3"/>
      <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.015" contype="0" conaffinity="0"/>
      <body name="link2" pos="0.3 0 0">
        <joint name="j2" type="hinge" axis="0 0 1" damping="1.0" range="-2.8 2.8"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.015" contype="0" conaffinity="0"/>
        <body name="tip" pos="0.3 0 0">
          <site name="tip_site" size="0.02"/>
          <geom name="tip" type="sphere" size="0.02" mass="0.05" rgba=".2 .4 .9 1"/>
        </body>
      </body>
    </body>
    <body name="box" pos="0.4 0.0 0.03">
      <freejoint/>
      <geom name="box" type="box" size="0.03 0.03 0.03" mass="0.2" rgba=".9 .5 .2 1"/>
    </body>
    <site name="goal" pos="0.45 0.2 0.001" size="0.03" rgba="0 .8 0 .4"/>
  </worldbody>
  <actuator>
    <position joint="j1" kp="60"/>
    <position joint="j2" kp="60"/>
  </actuator>
  <sensor>
    <force site="tip_site"/>
  </sensor>
</mujoco>
"""

L1 = L2 = 0.3


def ik(x, y):
    """Planar 2-link inverse kinematics (elbow-down)."""
    r2 = x * x + y * y
    c2 = np.clip((r2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2), -1, 1)
    q2 = np.arccos(c2)
    q1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    return np.array([q1, q2])


class PushEnv:
    def __init__(self, seed=0, max_steps=300, frame_skip=25):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.max_steps, self.frame_skip = max_steps, frame_skip
        self.box_qadr = self.model.jnt_qposadr[self.model.body_jntadr[self.model.body("box").id]]
        self.goal = np.zeros(2)

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        bx = self.rng.uniform(0.35, 0.45); by = self.rng.uniform(-0.05, 0.05)
        self.data.qpos[self.box_qadr:self.box_qadr + 3] = [bx, by, 0.03]
        self.goal = np.array([bx + self.rng.uniform(-0.05, 0.05), by + self.rng.uniform(0.12, 0.18)])
        self.model.site("goal").pos[:2] = self.goal
        q0 = ik(0.25, -0.15)
        self.data.qpos[:2] = q0; self.data.ctrl[:] = q0
        mujoco.mj_forward(self.model, self.data)
        self.t = 0
        return self.obs()

    def tip(self):
        return self.data.site("tip_site").xpos[:2].copy()

    def box(self):
        return self.data.qpos[self.box_qadr:self.box_qadr + 2].copy()

    def force(self):
        return self.data.sensordata[:3].copy()

    def obs(self):
        return np.concatenate([self.data.qpos[:2], self.data.qvel[:2], self.tip(), self.box(), self.goal,
                               self.force() / 10.0])

    def step(self, tip_target):
        """Action = Cartesian fingertip target (x, y); a joint position controller tracks it."""
        self.data.ctrl[:] = ik(*np.clip(tip_target, [-0.55, -0.55], [0.55, 0.55]))
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.t += 1
        dist = np.linalg.norm(self.box() - self.goal)
        done = dist < 0.025 or self.t >= self.max_steps
        return self.obs(), -dist, done, {"success": dist < 0.025, "dist": dist}
