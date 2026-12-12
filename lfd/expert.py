"""Scripted demonstrator: approach behind the box, then push toward the goal.

Stands in for a human teleoperator; noise is injected so demonstrations vary.
"""
import numpy as np


class ScriptedExpert:
    def __init__(self, rng, noise=0.004):
        self.rng, self.noise, self.phase = rng, noise, 0

    def reset(self):
        self.phase = 0

    def act(self, env):
        tip, box, goal = env.tip(), env.box(), env.goal
        d = goal - box; d /= (np.linalg.norm(d) + 1e-9)
        pre = box - 0.06 * d
        if self.phase == 0:
            tgt = tip + np.clip(pre - tip, -0.02, 0.02)
            if np.linalg.norm(pre - tip) < 0.01:
                self.phase = 1
        else:
            push = box - 0.035 * d
            tgt = tip + np.clip(push + 0.03 * d - tip, -0.012, 0.012)
            if np.linalg.norm(push - tip) > 0.05:  # lost contact geometry: re-approach
                self.phase = 0
        return tgt + self.rng.normal(0, self.noise, 2)
