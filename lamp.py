# Luminaria articulada. Anda em saltos por um circuito; a cada quatro saltos
# faz uma pirueta (bracos esticados, uma volta completa no ar).
# Fase u em [0, 1] por salto, poses interpoladas por Catmull-Rom.

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import mathx as mx
from material import Material

BASE_R = 0.26
BASE_H = 0.06
JOINT_Y = 0.09
L1 = 0.62          # braco inferior
L2 = 0.55          # braco superior
ROD_R = 0.020
ROD_DX = 0.035     # cada braco tem duas hastes paralelas
SHADE_R = 0.16
SHADE_LEN = 0.22
NECK = 0.04

BODY = Material((0.86, 0.84, 0.78), spec=0.7, shininess=64.0, env=0.12)
JOINT = Material((0.18, 0.18, 0.20), spec=0.5, shininess=32.0)
SHADE = Material((0.88, 0.86, 0.80), spec=0.8, shininess=96.0, env=0.22)
BULB = Material((1.0, 0.92, 0.70), emissive=3.5)

# poses: (a0, a1, a2, inclinacao da base)
REST = (-0.30, 1.25, 1.35, 0.0)
CROUCH = (-0.78, 2.15, 0.95, 0.0)
STRETCH = (0.12, 0.35, 0.95, -0.22)
TUCK = (-0.25, 1.65, 1.05, 0.0)
REACH = (0.00, 0.85, 1.15, 0.18)
ABSORB = (-0.65, 1.95, 1.20, 0.0)
# pirueta: bracos esticados, cupula para cima
POINTE = (0.02, 0.10, 0.35, 0.0)

T_TAKEOFF = 0.38
T_LAND = 0.78

HOP_KEYS = [(0.00, REST), (0.28, CROUCH), (T_TAKEOFF, STRETCH), (0.56, TUCK),
            (0.72, REACH), (0.86, ABSORB), (1.00, REST)]
PIROUETTE_KEYS = [(0.00, REST), (0.28, CROUCH), (T_TAKEOFF, STRETCH), (0.48, POINTE),
                  (0.66, POINTE), (0.74, REACH), (0.86, ABSORB), (1.00, REST)]

WAYPOINTS = [(-2.3, 1.25), (-1.15, 1.05), (0.05, 0.75), (0.75, -0.30),
             (0.70, -1.40), (-0.55, -1.00), (-1.75, -0.55), (-2.65, 0.20)]


def _catmull_rom (keys: list[tuple[float, tuple]], u: float) -> np.ndarray:
  ts = [k[0] for k in keys]
  ps = [np.array(k[1], dtype=np.float64) for k in keys]
  n = len(keys)
  i = max(0, min(n - 2, int(np.searchsorted(ts, u, side="right")) - 1))
  t0, t1 = ts[i], ts[i + 1]
  h = t1 - t0
  s = (u - t0) / h

  def tangent (k: int) -> np.ndarray:
    # comeca e termina em repouso
    if k == 0 or k == n - 1:
      return np.zeros_like(ps[0])
    return (ps[k + 1] - ps[k - 1]) / (ts[k + 1] - ts[k - 1])

  m0, m1 = tangent(i) * h, tangent(i + 1) * h
  s2, s3 = s * s, s * s * s
  return ((2 * s3 - 3 * s2 + 1) * ps[i] + (s3 - 2 * s2 + s) * m0
          + (-2 * s3 + 3 * s2) * ps[i + 1] + (s3 - s2) * m1)


def _angle_diff (a: float, b: float) -> float:
  return (b - a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class Landing:
  position: tuple[float, float, float]
  strength: float


class Lamp:
  def __init__ (self) -> None:
    self.reset()

  def reset (self) -> None:
    self.hop = 0
    self.u = 0.0
    self.pos = np.array((WAYPOINTS[0][0], 0.0, WAYPOINTS[0][1]))
    self.yaw = self._heading(0)
    self._start_hop()
    self.landings: list[Landing] = []
    self.update(0.0)

  def is_pirouette (self) -> bool:
    return self.hop % 4 == 3

  def _heading (self, hop: int) -> float:
    a = WAYPOINTS[hop % len(WAYPOINTS)]
    b = WAYPOINTS[(hop + 1) % len(WAYPOINTS)]
    return math.atan2(b[0] - a[0], b[1] - a[1])

  def _start_hop (self) -> None:
    a = WAYPOINTS[self.hop % len(WAYPOINTS)]
    b = WAYPOINTS[(self.hop + 1) % len(WAYPOINTS)]
    self.p0 = np.array((a[0], 0.0, a[1]))
    self.p1 = np.array((b[0], 0.0, b[1]))
    self.yaw0 = self.yaw
    self.yaw1 = self.yaw0 + _angle_diff(self.yaw0, self._heading(self.hop))
    if self.is_pirouette():
      self.duration, self.height, self.keys = 1.9, 0.95, PIROUETTE_KEYS
    else:
      self.duration, self.height, self.keys = 1.25, 0.45, HOP_KEYS

  def update (self, dt: float) -> None:
    u_prev = self.u
    self.u += dt / self.duration
    if u_prev < T_LAND <= self.u:
      strength = 3.2 if self.is_pirouette() else 1.8
      self.landings.append(Landing(tuple(self.p1), strength))
    while self.u >= 1.0:
      self.u -= 1.0
      self.yaw = self.yaw1
      self.hop += 1
      self._start_hop()
    self._evaluate()

  def pop_landings (self) -> list[Landing]:
    out, self.landings = self.landings, []
    return out

  def _evaluate (self) -> None:
    u = self.u
    a0, a1, a2, pitch = _catmull_rom(self.keys, u)
    self.angles = (a0, a1, a2)
    self.pitch = pitch
    self.yaw = mx.lerp(self.yaw0, self.yaw1, mx.smoothstep(0.02, 0.30, u))
    if self.is_pirouette():
      self.yaw += 2.0 * math.pi * mx.smoothstep(T_TAKEOFF, 0.72, u)
    s = min(max((u - T_TAKEOFF) / (T_LAND - T_TAKEOFF), 0.0), 1.0)
    self.pos = mx.lerp(self.p0, self.p1, s)
    self.pos[1] = 4.0 * self.height * s * (1.0 - s)

  def frames (self) -> dict[str, np.ndarray]:
    a0, a1, a2 = self.angles
    base = mx.translate(*self.pos) @ mx.rotate_y(self.yaw)
    # gira em torno da borda que fica no chao
    edge = -BASE_R if self.pitch < 0.0 else BASE_R
    base = base @ mx.translate(0, 0, edge) @ mx.rotate_x(self.pitch) @ mx.translate(0, 0, -edge)
    ja = base @ mx.translate(0, JOINT_Y, 0) @ mx.rotate_x(a0)
    jb = ja @ mx.translate(0, L1, 0) @ mx.rotate_x(a1)
    jc = jb @ mx.translate(0, L2, 0) @ mx.rotate_x(a2)
    return {"base": base, "ja": ja, "jb": jb, "jc": jc}

  def draw_items (self) -> list[tuple[str, np.ndarray, Material]]:
    f = self.frames()
    items = [
      ("cylinder", f["base"] @ mx.scale(BASE_R, BASE_H, BASE_R), BODY),
      ("cylinder", f["base"] @ mx.translate(0, BASE_H, 0) @ mx.scale(0.07, 0.03, 0.07), JOINT),
      ("sphere", f["ja"] @ mx.scale(0.045), JOINT),
      ("sphere", f["jb"] @ mx.scale(0.042), JOINT),
      ("sphere", f["jc"] @ mx.scale(0.038), JOINT),
    ]
    for frame, length in ((f["ja"], L1), (f["jb"], L2)):
      for dx in (-ROD_DX, ROD_DX):
        items.append(("cylinder", frame @ mx.translate(dx, 0, 0) @ mx.scale(ROD_R, length, ROD_R), BODY))
    head = f["jc"]
    items.append(("cylinder", head @ mx.scale(0.03, NECK + 0.02, 0.03), JOINT))
    shade = head @ mx.translate(0, NECK + SHADE_LEN, 0) @ mx.rotate_x(math.pi) @ mx.scale(SHADE_R, SHADE_LEN, SHADE_R)
    items.append(("shade", shade, SHADE))
    items.append(("sphere", head @ mx.translate(0, NECK + SHADE_LEN - 0.015, 0) @ mx.scale(0.075), BULB))
    return items

  def spot (self) -> tuple[np.ndarray, np.ndarray]:
    head = self.frames()["jc"]
    pos = (head @ np.array((0.0, NECK + SHADE_LEN + 0.01, 0.0, 1.0)))[:3]
    d = (head @ np.array((0.0, 1.0, 0.0, 0.0)))[:3]
    return pos, d / np.linalg.norm(d)

  def head_position (self) -> np.ndarray:
    return (self.frames()["jc"] @ np.array((0.0, 0.0, 0.0, 1.0)))[:3]
