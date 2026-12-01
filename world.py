from __future__ import annotations

import math
import time

import numpy as np

import mathx as mx
from ballpit import BallPit
from camera import OrbitCamera
from environment import HORIZON
from lamp import Lamp
from material import KIND_FLOOR, KIND_MIRROR, Material
from renderer import DrawItem, FrameData, Settings

LIGHT_POS = np.array((3.5, 9.0, 3.0))
LIGHT_TARGET = (0.0, 0.0, -0.4)
LIGHT_COLOR = np.array((1.0, 0.95, 0.88)) * 1.7
FILL_POS = [np.array((2.3, 1.7, -0.9)), np.array((-2.9, 1.3, -1.9))]
FILL_COLOR = [np.array((1.0, 0.35, 0.75)) * 1.1, np.array((0.25, 0.70, 1.0)) * 1.1]
LAMP_COLOR = np.array((1.0, 0.85, 0.60)) * 3.5
LAMP_COS = (math.cos(math.radians(38.0)), math.cos(math.radians(24.0)))
AMBIENT = np.array((0.20, 0.24, 0.30))
FOG = np.array((*HORIZON, 0.028))

MIRROR_RECT = (-2.9, -0.35, 0.1, 1.85)   # x0, z0, x1, z1
PIT_CENTER = (2.3, 0.02, -0.9)
PIT_HALF = 0.85
PIT_WALL = 0.08
PIT_HEIGHT = 0.42

FLOOR = Material((1.0, 1.0, 1.0), spec=0.15, shininess=16.0, kind=KIND_FLOOR)
MIRROR = Material((0.03, 0.05, 0.07), spec=1.0, shininess=200.0, kind=KIND_MIRROR)
RIM = Material((0.36, 0.25, 0.17), spec=0.2, shininess=16.0)
PIT_WALLS = Material((0.15, 0.38, 0.85), spec=0.5, shininess=48.0)
PIT_BASE = Material((0.95, 0.80, 0.25), spec=0.1, shininess=8.0)
CHROME = Material((0.95, 0.95, 0.97), spec=1.0, shininess=256.0, env=0.92)
STONE = Material((0.55, 0.55, 0.58), spec=0.15, shininess=12.0)
BULB_FILL = [Material(tuple(c / np.max(c)), emissive=2.5) for c in FILL_COLOR]


def _box (sx, sy, sz, x, y, z, yaw: float = 0.0) -> np.ndarray:
  # base apoiada em y
  return mx.translate(x, y + sy / 2, z) @ mx.rotate_y(yaw) @ mx.scale(sx, sy, sz)


def _ball (r, x, y, z) -> np.ndarray:
  return mx.translate(x, y, z) @ mx.scale(r)


def _plastic (rgb) -> Material:
  return Material(rgb, spec=0.55, shininess=64.0, env=0.06)


def static_items () -> list[DrawItem]:
  items = [DrawItem("plane", mx.scale(80.0, 1.0, 80.0), FLOOR)]

  x0, z0, x1, z1 = MIRROR_RECT
  cx, cz, w, d = (x0 + x1) / 2, (z0 + z1) / 2, x1 - x0, z1 - z0
  items.append(DrawItem("plane", mx.translate(cx, 0.0, cz) @ mx.scale(w, 1.0, d), MIRROR))
  t, h = 0.10, 0.05
  items += [
    DrawItem("cube", _box(w + 2 * t, h, t, cx, 0, z0 - t / 2), RIM),
    DrawItem("cube", _box(w + 2 * t, h, t, cx, 0, z1 + t / 2), RIM),
    DrawItem("cube", _box(t, h, d, x0 - t / 2, 0, cz), RIM),
    DrawItem("cube", _box(t, h, d, x1 + t / 2, 0, cz), RIM),
  ]

  px, py, pz = PIT_CENTER
  a, wt, hh = PIT_HALF, PIT_WALL, PIT_HEIGHT
  items += [
    DrawItem("cube", _box(2 * a, py, 2 * a, px, 0, pz), PIT_BASE),
    DrawItem("cube", _box(2 * (a + wt), hh, wt, px, 0, pz - a - wt / 2), PIT_WALLS),
    DrawItem("cube", _box(2 * (a + wt), hh, wt, px, 0, pz + a + wt / 2), PIT_WALLS),
    DrawItem("cube", _box(wt, hh, 2 * a, px - a - wt / 2, 0, pz), PIT_WALLS),
    DrawItem("cube", _box(wt, hh, 2 * a, px + a + wt / 2, 0, pz), PIT_WALLS),
  ]

  items += [
    DrawItem("cube", _box(0.75, 0.30, 0.75, -0.7, 0, -2.5, 0.3), STONE),
    DrawItem("sphere", _ball(0.55, -0.7, 0.85, -2.5), CHROME),
  ]

  items += [
    DrawItem("cube", _box(0.45, 0.45, 0.45, 0.75, 0.0, -2.75, 0.35), _plastic((0.85, 0.15, 0.12))),
    DrawItem("cube", _box(0.36, 0.36, 0.36, 0.78, 0.45, -2.72, -0.25), _plastic((0.95, 0.75, 0.10))),
    DrawItem("cube", _box(0.28, 0.28, 0.28, 0.74, 0.81, -2.76, 0.6), _plastic((0.15, 0.65, 0.30))),
    DrawItem("cube", _box(0.40, 0.40, 0.40, -3.4, 0.0, -1.0, 0.5), _plastic((0.55, 0.25, 0.75))),
    DrawItem("cylinder", mx.translate(-3.6, 0.0, 1.8) @ mx.scale(0.22, 0.9, 0.22), _plastic((0.95, 0.45, 0.10))),
    DrawItem("sphere", _ball(0.22, -3.6, 1.12, 1.8), _plastic((0.10, 0.55, 0.85))),
    DrawItem("sphere", _ball(0.35, 1.6, 0.35, 1.7), _plastic((0.95, 0.55, 0.15))),
    DrawItem("sphere", _ball(0.20, 2.2, 0.20, 1.25), _plastic((0.20, 0.75, 0.70))),
  ]

  items += [DrawItem("sphere", _ball(0.05, *p), m) for p, m in zip(FILL_POS, BULB_FILL)]
  return items


class World:
  def __init__ (self) -> None:
    self.static = static_items()
    self.lamp = Lamp()
    self.pit = BallPit(center=PIT_CENTER, half=PIT_HALF, wall_height=PIT_HEIGHT)
    self.ball_materials = [_plastic(tuple(c)) for c in self.pit.colors]
    self.camera = OrbitCamera()
    self.time = 0.0
    self.animate_lamp = True
    self.animate_pit = True
    self.follow_lamp = False
    self.physics_ms = 0.0
    light_proj = mx.perspective(62.0, 1.0, 4.0, 20.0)
    self.light_view_proj = light_proj @ mx.look_at(LIGHT_POS, LIGHT_TARGET)

  def update (self, dt: float) -> None:
    self.time += dt
    if self.animate_lamp:
      self.lamp.update(dt)
      for land in self.lamp.pop_landings():
        self.pit.kick(land.position, land.strength)
    if self.animate_pit:
      t0 = time.perf_counter()
      self.pit.step(dt)
      self.physics_ms = (time.perf_counter() - t0) * 1e3

  def items (self) -> list[DrawItem]:
    out = list(self.static)
    out += [DrawItem(m, trf, mat) for m, trf, mat in self.lamp.draw_items()]
    r = self.pit.r
    out += [DrawItem("sphere", _ball(r, *p), mat) for p, mat in zip(self.pit.p, self.ball_materials)]
    return out

  def view (self, aspect: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if self.follow_lamp:
      base = self.lamp.frames()["base"]
      fwd = base[:3, 2].copy()
      fwd[1] = 0.0
      fwd /= np.linalg.norm(fwd) + 1e-9
      lp = self.lamp.pos * np.array((1.0, 0.0, 1.0))
      eye = lp - 2.4 * fwd + np.array((0.0, 1.5, 0.0))
      target = lp + 0.8 * fwd + np.array((0.0, 0.5, 0.0))
      return mx.look_at(eye, target), mx.perspective(55.0, aspect, 0.05, 80.0), eye
    return self.camera.view(), self.camera.projection(aspect), self.camera.eye()

  def frame_data (self, aspect: float, settings: Settings) -> FrameData:
    view, proj, eye = self.view(aspect)
    lamp_pos, lamp_dir = self.lamp.spot()
    return FrameData(
      view=view, proj=proj, eye=np.asarray(eye, dtype=np.float64), items=self.items(),
      light_pos=LIGHT_POS, light_color=LIGHT_COLOR, light_view_proj=self.light_view_proj,
      lamp_pos=lamp_pos, lamp_dir=lamp_dir, lamp_color=LAMP_COLOR, lamp_cos=LAMP_COS,
      fill_pos=FILL_POS, fill_color=FILL_COLOR, ambient=AMBIENT, fog=FOG,
      mirror_rect=MIRROR_RECT, time=self.time, settings=settings,
    )
