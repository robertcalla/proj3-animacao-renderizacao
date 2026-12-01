# Piscina de bolas. Euler semi-implicito com sub-passos, colisao entre bolas
# por impulso e correcao de posicao.

from __future__ import annotations

import colorsys

import numpy as np

GRAVITY = np.array((0.0, -9.8, 0.0), dtype=np.float64)


class BallPit:
  def __init__ (self, center=(2.3, 0.0, -0.9), half=0.85, wall_height=0.42,
                n: int = 50, radius: float = 0.11, seed: int = 3) -> None:
    self.center = np.array(center, dtype=np.float64)
    self.half = half            # meia largura interna
    self.wall_height = wall_height
    self.n = n
    self.r = radius
    self.restitution = 0.72      # bola-bola
    self.wall_restitution = 0.6
    self.floor_restitution = 0.55
    self.friction = 1.6          # amortecimento tangencial no chao (1/s)
    self.substeps = 4
    self.iterations = 2          # iteracoes do resolvedor de contatos
    self.rng = np.random.default_rng(seed)
    hues = np.linspace(0.0, 1.0, n, endpoint=False)
    self.rng.shuffle(hues)
    self.colors = np.array([colorsys.hsv_to_rgb(h, 0.75, 0.95) for h in hues], dtype=np.float32)
    self.reset()

  def reset (self) -> None:
    side = int(np.ceil(np.sqrt(self.n)))
    pos = []
    for k in range(self.n):
      i, j = k % side, k // side
      x = (i + 0.5) / side * 2.0 - 1.0
      z = (j + 0.5) / side * 2.0 - 1.0
      pos.append((x * (self.half - self.r) * 0.9, 0.8 + 0.35 * (k % 5) + self.rng.random() * 0.3,
                  z * (self.half - self.r) * 0.9))
    self.p = np.array(pos) + self.center
    self.v = self.rng.normal(0.0, 0.4, (self.n, 3))

  def kick (self, origin, strength: float) -> None:
    o = np.asarray(origin, dtype=np.float64)
    d = self.p - o
    d[:, 1] = 0.0
    dist = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    fall = strength * np.exp(-dist / 1.2)
    up = np.zeros_like(self.v)
    up[:, 1] = 1.0
    jitter = self.rng.normal(0.0, 0.25, self.v.shape)
    self.v += fall * (up * (1.6 + self.rng.random((self.n, 1))) + 0.8 * d / dist + jitter)

  def throw (self) -> None:
    self.v += self.rng.normal(0.0, 1.2, self.v.shape) + np.array((0.0, 4.5, 0.0))

  def step (self, dt: float) -> None:
    dt = min(dt, 1.0 / 30.0)
    h = dt / self.substeps
    for _ in range(self.substeps):
      self.v += GRAVITY * h
      self.p += self.v * h
      for _ in range(self.iterations):
        self._collide_balls()
      self._collide_walls(h)

  def _collide_balls (self) -> None:
    d = self.p[:, None, :] - self.p[None, :, :]           # (n, n, 3)
    dist = np.linalg.norm(d, axis=-1)
    i, j = np.nonzero(np.triu(dist < 2.0 * self.r, k=1))
    if i.size == 0:
      return
    dij = dist[i, j][:, None]
    nrm = d[i, j] / np.maximum(dij, 1e-9)
    corr = 0.5 * (2.0 * self.r - dij) * nrm
    np.add.at(self.p, i, corr)
    np.add.at(self.p, j, -corr)
    # massas iguais
    vrel = np.sum((self.v[i] - self.v[j]) * nrm, axis=1, keepdims=True)
    approaching = vrel < 0.0
    imp = np.where(approaching, -0.5 * (1.0 + self.restitution) * vrel, 0.0) * nrm
    np.add.at(self.v, i, imp)
    np.add.at(self.v, j, -imp)

  def _collide_walls (self, h: float) -> None:
    lo = self.center - self.half + self.r
    hi = self.center + self.half - self.r
    for axis in (0, 2):
      # paredes infinitas, nenhuma bola escapa
      below = self.p[:, axis] < lo[axis]
      above = self.p[:, axis] > hi[axis]
      for mask, bound, sign in ((below, lo[axis], 1.0), (above, hi[axis], -1.0)):
        self.p[mask, axis] = bound
        vn = self.v[mask, axis] * sign
        self.v[mask, axis] = np.where(vn < 0.0, -vn * self.wall_restitution, vn) * sign
    floor = self.center[1] + self.r
    hit = self.p[:, 1] < floor
    self.p[hit, 1] = floor
    vy = self.v[hit, 1]
    self.v[hit, 1] = np.where(vy < 0.0, -vy * self.floor_restitution, vy)
    # atrito, senao as bolas rolam para sempre
    on_floor = self.p[:, 1] < floor + 0.01
    self.v[on_floor, 0] *= max(0.0, 1.0 - self.friction * h)
    self.v[on_floor, 2] *= max(0.0, 1.0 - self.friction * h)

  def kinetic_energy (self) -> float:
    return float(0.5 * np.sum(self.v ** 2))
