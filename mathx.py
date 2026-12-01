# matrizes em convencao M @ v; WGSL e column-major, entao vai M.T (as_gpu)

from __future__ import annotations

import math

import numpy as np


def identity () -> np.ndarray:
  return np.eye(4, dtype=np.float32)


def translate (x: float, y: float, z: float) -> np.ndarray:
  m = identity()
  m[:3, 3] = (x, y, z)
  return m


def scale (x: float, y: float | None = None, z: float | None = None) -> np.ndarray:
  y = x if y is None else y
  z = x if z is None else z
  return np.diag([x, y, z, 1.0]).astype(np.float32)


def rotate_x (a: float) -> np.ndarray:
  c, s = math.cos(a), math.sin(a)
  m = identity()
  m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
  return m


def rotate_y (a: float) -> np.ndarray:
  c, s = math.cos(a), math.sin(a)
  m = identity()
  m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
  return m


def rotate_z (a: float) -> np.ndarray:
  c, s = math.cos(a), math.sin(a)
  m = identity()
  m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
  return m


def normalize (v) -> np.ndarray:
  v = np.asarray(v, dtype=np.float32)
  n = float(np.linalg.norm(v))
  return v / n if n > 0.0 else v


def look_at (eye, center, up=(0.0, 1.0, 0.0)) -> np.ndarray:
  eye = np.asarray(eye, dtype=np.float32)
  f = normalize(np.asarray(center, dtype=np.float32) - eye)
  s = normalize(np.cross(f, up))
  if not np.any(s):
    s = normalize(np.cross(f, (0.0, 0.0, 1.0)))
  u = np.cross(s, f)
  m = identity()
  m[0, :3], m[1, :3], m[2, :3] = s, u, -f
  m[:3, 3] = (-s @ eye, -u @ eye, f @ eye)
  return m


def perspective (fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
  # z em [0, 1]
  f = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
  m = np.zeros((4, 4), dtype=np.float32)
  m[0, 0] = f / aspect
  m[1, 1] = f
  m[2, 2] = far / (near - far)
  m[2, 3] = near * far / (near - far)
  m[3, 2] = -1.0
  return m


def normal_matrix (model: np.ndarray) -> np.ndarray:
  # 4x4 por causa do alinhamento no buffer
  n = identity()
  n[:3, :3] = np.linalg.inv(model[:3, :3]).T
  return n


def mirror_y () -> np.ndarray:
  return scale(1.0, -1.0, 1.0)


def as_gpu (m: np.ndarray) -> np.ndarray:
  return np.ascontiguousarray(m.T, dtype=np.float32)


def smoothstep (e0: float, e1: float, x: float) -> float:
  t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
  return t * t * (3.0 - 2.0 * t)


def lerp (a, b, t: float):
  return a + (b - a) * t
