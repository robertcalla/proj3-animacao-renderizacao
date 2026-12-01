# video de demonstracao: python gerar_video.py [saida.mp4]

from __future__ import annotations

import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import mathx as mx
from app import create_device, create_renderer, offscreen_target, read_rgb
from renderer import Settings
from world import World

W, H, FPS = 1280, 720, 30
HERE = os.path.dirname(os.path.abspath(__file__))

# (tempo, alvo, yaw, pitch, distancia)
KEYS = [
  (0.0, (0.0, 0.35, -0.35), 0.38, 0.40, 8.2),
  (7.0, (0.0, 0.35, -0.35), 2.60, 0.55, 8.0),
  (10.0, (0.0, 0.35, -0.35), 3.80, 0.35, 7.5),
  (13.0, (2.3, 0.3, -0.9), 6.60, 0.60, 3.6),
  (19.0, (2.3, 0.3, -0.9), 7.10, 0.70, 3.4),
  (28.0, (-1.3, 0.4, 0.5), 6.63, 0.32, 4.6),
  (34.0, (-1.3, 0.4, 0.5), 6.95, 0.28, 4.6),
  (36.0, (0.2, 0.3, -2.8), 3.78, 0.75, 3.4),
  (42.0, (0.2, 0.3, -2.8), 3.95, 0.75, 3.4),
  (44.0, (-0.7, 0.8, -2.5), 6.48, 0.25, 2.6),
  (49.0, (-0.7, 0.8, -2.5), 6.70, 0.25, 2.6),
  (52.0, (0.0, 0.35, -0.35), 6.66, 0.40, 8.2),
  (56.0, (0.0, 0.35, -0.35), 7.20, 0.45, 8.2),
]
DURATION = 56.0
FOLLOW = (19.5, 27.5)


def camera_at (t: float):
  for a, b in zip(KEYS, KEYS[1:]):
    if t <= b[0]:
      s = mx.smoothstep(a[0], b[0], t)
      return [mx.lerp(np.array(x, float), np.array(y, float), s) for x, y in zip(a[1:], b[1:])]
  return [np.array(x, float) for x in KEYS[-1][1:]]


def script (t: float, s: Settings, w: World) -> str:
  s.msaa, s.shadows, s.pcf_radius, s.reflection, s.env_reflection = 4, True, 2, True, True
  w.follow_lamp = FOLLOW[0] <= t < FOLLOW[1]
  if t < 10.0:
    return "Câmera orbital: giro em torno da cena"
  if t < 19.5:
    return "Piscina de bolas: 50 bolas, física em CPU (espaço joga as bolas)"
  if t < 27.5:
    return "Câmera que acompanha a luminária (tecla v)"
  if t < 34.0:
    s.reflection = not (30.0 <= t < 32.0)
    return "Reflexão planar com stencil: " + ("ligada" if s.reflection else "desligada")
  if t < 43.0:
    if t < 38.0:
      s.shadows = False
      return "Shadow mapping: sem sombra"
    if t < 40.5:
      s.pcf_radius = 0
      return "Shadow mapping: sem filtro"
    return "Shadow mapping: PCF 5x5"
  if t < 50.0:
    s.env_reflection = not (45.5 <= t < 47.5)
    return "Reflexão de ambiente (cube map): " + ("ligada" if s.env_reflection else "desligada")
  return "INF1761 - Projeto 3"


def caption (img: np.ndarray, text: str, font) -> np.ndarray:
  im = Image.fromarray(img)
  d = ImageDraw.Draw(im, "RGBA")
  box = d.textbbox((0, 0), text, font=font)
  d.rectangle((20, H - 62, 40 + box[2], H - 20), fill=(0, 0, 0, 170))
  d.text((30, H - 56), text, fill=(255, 255, 255), font=font)
  return np.asarray(im)


def main () -> None:
  out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "video", "projeto3.mp4")
  os.makedirs(os.path.dirname(out), exist_ok=True)
  device = create_device()
  renderer = create_renderer(device)
  tex = offscreen_target(device, W, H)
  world = World()
  settings = Settings()
  try:
    font = ImageFont.truetype("arial.ttf", 26)
  except OSError:
    font = ImageFont.load_default()
  writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
  n = int(DURATION * FPS)
  for k in range(n):
    t = k / FPS
    if abs(t - 14.0) < 0.5 / FPS:
      world.pit.throw()
    world.update(1.0 / FPS)
    target, yaw, pitch, dist = camera_at(t)
    cam = world.camera
    cam.target, cam.yaw, cam.pitch, cam.distance = target, float(yaw), float(pitch), float(dist)
    text = script(t, settings, world)
    renderer.render(tex, world.frame_data(W / H, settings))
    img = caption(read_rgb(device, tex), text, font)
    writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if k % FPS == 0:
      print(f"\r{t:5.1f}/{DURATION:.0f} s", end="", flush=True)
  writer.release()
  print("\nsalvo", os.path.relpath(out))


if __name__ == "__main__":
  main()
