# cube map do ceu, usado no skybox e na reflexao de ambiente

from __future__ import annotations

import numpy as np
import wgpu

HORIZON = np.array((0.78, 0.84, 0.93), dtype=np.float32)
ZENITH = np.array((0.22, 0.42, 0.82), dtype=np.float32)
GROUND_NEAR = np.array((0.42, 0.40, 0.36), dtype=np.float32)
GROUND_FAR = np.array((0.20, 0.19, 0.18), dtype=np.float32)


def _face_dirs (face: int, size: int) -> np.ndarray:
  # ordem das faces em WebGPU: +x, -x, +y, -y, +z, -z
  c = (np.arange(size) + 0.5) / size * 2.0 - 1.0
  u, v = np.meshgrid(c, c)  # v cresce para baixo
  one = np.ones_like(u)
  d = [
    (one, -v, -u), (-one, -v, u), (u, one, v),
    (u, -one, -v), (u, -v, one), (-u, -v, -one),
  ][face]
  d = np.stack(d, axis=-1)
  return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _value_noise (p: np.ndarray, table: np.ndarray) -> np.ndarray:
  n = table.shape[0]
  i = np.floor(p).astype(np.int64)
  f = p - i
  f = f * f * (3.0 - 2.0 * f)
  i0, j0 = i[..., 0] % n, i[..., 1] % n
  i1, j1 = (i0 + 1) % n, (j0 + 1) % n
  a, b = table[i0, j0], table[i1, j0]
  c, d = table[i0, j1], table[i1, j1]
  return (a * (1 - f[..., 0]) + b * f[..., 0]) * (1 - f[..., 1]) + (c * (1 - f[..., 0]) + d * f[..., 0]) * f[..., 1]


def _fbm (p: np.ndarray, table: np.ndarray, octaves: int = 5) -> np.ndarray:
  s, amp, total = 1.0, 0.5, 0.0
  for _ in range(octaves):
    total = total + amp * _value_noise(p * s, table)
    s *= 2.03
    amp *= 0.5
  return total


def sky_color (d: np.ndarray, sun_dir: np.ndarray, table: np.ndarray) -> np.ndarray:
  y = d[..., 1:2]
  up = np.clip(y, 0.0, 1.0)
  sky = HORIZON + (ZENITH - HORIZON) * np.power(up, 0.6)

  # nuvens projetadas num plano acima da camera
  t = 1.0 / np.maximum(d[..., 1], 0.05)
  uv = d[..., [0, 2]] * t[..., None] * 1.6
  cloud = _fbm(uv, table)
  cover = np.clip((cloud - 0.48) * 3.0, 0.0, 1.0) * np.clip(y[..., 0] * 4.0, 0.0, 1.0)
  sky = sky * (1 - 0.85 * cover[..., None]) + 0.95 * cover[..., None]

  cs = np.clip(d @ sun_dir, 0.0, 1.0)[..., None]
  sky = sky + np.array((1.0, 0.85, 0.6)) * (0.35 * cs ** 64 + 18.0 * (cs > 0.9985))

  down = np.clip(-y, 0.0, 1.0)
  ground = GROUND_NEAR + (GROUND_FAR - GROUND_NEAR) * np.power(down, 0.5)
  k = np.clip(y * 25.0 + 0.5, 0.0, 1.0)  # transicao suave no horizonte
  return (ground * (1 - k) + sky * k).astype(np.float32)


class Environment:
  def __init__ (self, device: wgpu.GPUDevice, sun_dir, size: int = 256) -> None:
    sun = np.asarray(sun_dir, dtype=np.float32)
    sun = sun / np.linalg.norm(sun)
    table = np.random.default_rng(7).random((64, 64)).astype(np.float32)
    self.texture = device.create_texture(
      size=(size, size, 6), format="rgba16float",
      usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
    )
    for face in range(6):
      rgb = sky_color(_face_dirs(face, size), sun, table)
      rgba = np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,), np.float32)], axis=-1).astype(np.float16)
      device.queue.write_texture(
        {"texture": self.texture, "origin": (0, 0, face)}, rgba.tobytes(),
        {"bytes_per_row": size * 8, "rows_per_image": size}, (size, size, 1),
      )
    self.view = self.texture.create_view(dimension="cube")
    self.sampler = device.create_sampler(mag_filter="linear", min_filter="linear")
