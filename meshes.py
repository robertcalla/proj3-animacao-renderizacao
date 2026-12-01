# vertice: posicao, normal, uv

from __future__ import annotations

import math

import numpy as np
import wgpu

VERTEX_STRIDE = 8 * 4
VERTEX_LAYOUT = {
  "array_stride": VERTEX_STRIDE,
  "step_mode": "vertex",
  "attributes": [
    {"format": "float32x3", "offset": 0, "shader_location": 0},
    {"format": "float32x3", "offset": 12, "shader_location": 1},
    {"format": "float32x2", "offset": 24, "shader_location": 2},
  ],
}


class Mesh:
  def __init__ (self, device: wgpu.GPUDevice, name: str, vertices: np.ndarray, indices: np.ndarray) -> None:
    self.name = name
    self.vbo = device.create_buffer_with_data(data=vertices.astype(np.float32), usage=wgpu.BufferUsage.VERTEX)
    self.ibo = device.create_buffer_with_data(data=indices.astype(np.uint32), usage=wgpu.BufferUsage.INDEX)
    self.count = int(indices.size)

  def bind (self, rpass) -> None:
    rpass.set_vertex_buffer(0, self.vbo)
    rpass.set_index_buffer(self.ibo, wgpu.IndexFormat.uint32)


def _grid_indices (rows: int, cols: int, base: int = 0) -> list[int]:
  idx = []
  for i in range(rows):
    for j in range(cols):
      a = base + i * (cols + 1) + j
      b = a + cols + 1
      idx += [a, a + 1, b, a + 1, b + 1, b]
  return idx


def sphere (nstack: int = 32, nslice: int = 48) -> tuple[np.ndarray, np.ndarray]:
  verts = []
  for i in range(nstack + 1):
    phi = math.pi * (1.0 - i / nstack)  # linha 0 no polo sul
    for j in range(nslice + 1):
      theta = 2.0 * math.pi * j / nslice
      x = math.sin(phi) * math.sin(theta)
      y = math.cos(phi)
      z = math.sin(phi) * math.cos(theta)
      verts.append((x, y, z, x, y, z, j / nslice, 1.0 - i / nstack))
  return np.array(verts, dtype=np.float32), np.array(_grid_indices(nstack, nslice), dtype=np.uint32)


def cube () -> tuple[np.ndarray, np.ndarray]:
  faces = [
    ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
  ]
  verts, idx = [], []
  for n, u, v in faces:
    n, u, v = np.array(n), np.array(u), np.array(v)
    base = len(verts)
    for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
      p = 0.5 * (n + su * u + sv * v)
      verts.append((*p, *n, (su + 1) / 2, (1 - sv) / 2))
    idx += [base, base + 1, base + 2, base, base + 2, base + 3]
  return np.array(verts, dtype=np.float32), np.array(idx, dtype=np.uint32)


def frustum (r0: float, r1: float, nslice: int = 40, caps: bool = True) -> tuple[np.ndarray, np.ndarray]:
  # eixo y de 0 a 1; r0 == r1 da um cilindro
  verts, idx = [], []
  slope = (r0 - r1)
  for i, (y, r) in enumerate(((0.0, r0), (1.0, r1))):
    for j in range(nslice + 1):
      t = 2.0 * math.pi * j / nslice
      s, c = math.sin(t), math.cos(t)
      n = np.array((s, slope, c))
      n /= np.linalg.norm(n)
      verts.append((r * s, y, r * c, *n, j / nslice, y))
  idx += _grid_indices(1, nslice)
  if caps:
    for y, r, ny in ((0.0, r0, -1.0), (1.0, r1, 1.0)):
      center = len(verts)
      verts.append((0.0, y, 0.0, 0.0, ny, 0.0, 0.5, 0.5))
      for j in range(nslice + 1):
        t = 2.0 * math.pi * j / nslice
        verts.append((r * math.sin(t), y, r * math.cos(t), 0.0, ny, 0.0,
                      0.5 + 0.5 * math.sin(t), 0.5 + 0.5 * math.cos(t)))
      for j in range(nslice):
        a, b = center + 1 + j, center + 2 + j
        idx += [center, a, b] if ny > 0 else [center, b, a]
  return np.array(verts, dtype=np.float32), np.array(idx, dtype=np.uint32)


def plane () -> tuple[np.ndarray, np.ndarray]:
  verts = [(-0.5, 0, 0.5, 0, 1, 0, 0, 1), (0.5, 0, 0.5, 0, 1, 0, 1, 1),
           (0.5, 0, -0.5, 0, 1, 0, 1, 0), (-0.5, 0, -0.5, 0, 1, 0, 0, 0)]
  return np.array(verts, dtype=np.float32), np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)


def create_meshes (device: wgpu.GPUDevice) -> dict[str, Mesh]:
  return {
    "sphere": Mesh(device, "sphere", *sphere()),
    "cube": Mesh(device, "cube", *cube()),
    "cylinder": Mesh(device, "cylinder", *frustum(1.0, 1.0)),
    "shade": Mesh(device, "shade", *frustum(1.0, 0.45)),
    "plane": Mesh(device, "plane", *plane()),
  }
