from __future__ import annotations

import numpy as np
import wgpu

from environment import Environment
from meshes import create_meshes
from renderer import Renderer
from world import LIGHT_POS


def create_device () -> wgpu.GPUDevice:
  adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
  features = [f for f in ("timestamp-query",) if f in adapter.features]
  return adapter.request_device_sync(required_features=features)


def create_renderer (device: wgpu.GPUDevice) -> Renderer:
  env = Environment(device, sun_dir=LIGHT_POS)
  return Renderer(device, create_meshes(device), env)


def read_rgb (device: wgpu.GPUDevice, tex: wgpu.GPUTexture) -> np.ndarray:
  w, h = tex.width, tex.height
  data = device.queue.read_texture({"texture": tex}, {"bytes_per_row": w * 4, "rows_per_image": h}, (w, h, 1))
  img = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
  if tex.format.startswith("bgra"):
    img = img[:, :, ::-1]
  return np.ascontiguousarray(img)


def offscreen_target (device: wgpu.GPUDevice, w: int, h: int) -> wgpu.GPUTexture:
  return device.create_texture(size=(w, h, 1), format="rgba8unorm",
                               usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
