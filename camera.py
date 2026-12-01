from __future__ import annotations

import math

import numpy as np

import mathx as mx

DEFAULT = {"target": (0.0, 0.35, -0.35), "yaw": 0.38, "pitch": 0.40, "distance": 8.2, "fovy": 45.0}


class OrbitCamera:
  def __init__ (self) -> None:
    self.reset()

  def reset (self) -> None:
    self.target = np.array(DEFAULT["target"], dtype=np.float64)
    self.yaw = DEFAULT["yaw"]
    self.pitch = DEFAULT["pitch"]
    self.distance = DEFAULT["distance"]
    self.fovy = DEFAULT["fovy"]

  def eye (self) -> np.ndarray:
    cp = math.cos(self.pitch)
    d = np.array((cp * math.sin(self.yaw), math.sin(self.pitch), cp * math.cos(self.yaw)))
    return self.target + self.distance * d

  def view (self) -> np.ndarray:
    return mx.look_at(self.eye(), self.target)

  def projection (self, aspect: float) -> np.ndarray:
    return mx.perspective(self.fovy, aspect, 0.05, 80.0)

  def orbit (self, dx: float, dy: float) -> None:
    self.yaw -= dx * 0.008
    # o espelho supoe a camera acima de y = 0
    self.pitch = min(max(self.pitch + dy * 0.008, 0.04), 1.45)

  def pan (self, dx: float, dy: float, height: float) -> None:
    k = 2.0 * self.distance * math.tan(math.radians(self.fovy) / 2.0) / height
    v = self.view()
    right, up = v[0, :3], v[1, :3]
    self.target += (-dx * right + dy * up) * k
    self.target[1] = max(self.target[1], 0.0)

  def zoom (self, amount: float) -> None:
    self.distance = min(max(self.distance * math.exp(amount), 1.5), 30.0)
