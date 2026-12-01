# python render_figuras.py [nome ...]

from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image, ImageDraw

from app import create_device, create_renderer, offscreen_target, read_rgb
from renderer import Settings
from world import World

W, H = 1280, 720
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figuras")

device = create_device()
renderer = create_renderer(device)
_targets: dict[tuple[int, int], object] = {}


def simulate (t: float, lamp: bool = True, pit: bool = True) -> World:
  w = World()
  w.animate_lamp, w.animate_pit = lamp, pit
  for _ in range(int(round(t * 60))):
    w.update(1.0 / 60.0)
  return w


def render (w: World, settings: Settings | None = None, size=(W, H), **cam) -> np.ndarray:
  c = w.camera
  for k, v in cam.items():
    setattr(c, k, np.array(v, dtype=np.float64) if k == "target" else v)
  if size not in _targets:
    _targets[size] = offscreen_target(device, *size)
  tex = _targets[size]
  renderer.render(tex, w.frame_data(size[0] / size[1], settings or Settings()))
  return read_rgb(device, tex)


def save (img: np.ndarray, name: str) -> None:
  path = os.path.join(OUT, name + ".png")
  Image.fromarray(img).save(path)
  print("salvo", os.path.relpath(path))


def crop_zoom (img: np.ndarray, x: int, y: int, w: int, h: int, k: int) -> np.ndarray:
  c = img[y:y + h, x:x + w]
  return np.repeat(np.repeat(c, k, axis=0), k, axis=1)


def label (img: np.ndarray, text: str) -> np.ndarray:
  im = Image.fromarray(img)
  d = ImageDraw.Draw(im)
  d.rectangle((0, 0, 9 * len(text) + 14, 26), fill=(0, 0, 0))
  d.text((7, 6), text, fill=(255, 255, 255))
  return np.asarray(im)


def row (*imgs: np.ndarray, gap: int = 6) -> np.ndarray:
  h = max(i.shape[0] for i in imgs)
  sep = np.full((h, gap, 3), 255, np.uint8)
  parts = []
  for i, im in enumerate(imgs):
    if i:
      parts.append(sep)
    parts.append(im)
  return np.concatenate(parts, axis=1)


def fig_visao_geral () -> None:
  w = simulate(6.0)
  save(render(w), "visao_geral")
  save(render(w, yaw=-2.3, pitch=0.55, distance=8.5, target=(0.2, 0.3, -0.6)), "visao_oposta")


def fig_msaa () -> None:
  w = simulate(6.0, lamp=True)
  view = dict(target=(0.5, 0.5, -0.4), yaw=0.75, pitch=0.30, distance=5.5)
  a = render(w, Settings(msaa=1), **view)
  b = render(w, Settings(msaa=4), **view)
  save(b, "msaa_cena")
  ys, xs = np.nonzero(np.any(a != b, axis=2))
  print("pixels diferentes:", len(xs), f"({100 * len(xs) / (W * H):.1f}%)")
  diff = (np.any(a != b, axis=2) * 255).astype(np.uint8)
  save(np.stack([255 - diff] * 3, axis=-1), "msaa_diferenca")
  return a, b


def fig_crops (a: np.ndarray, b: np.ndarray, box: tuple[int, int, int, int], name: str,
               texts: tuple[str, str] = ("sem MSAA (1 amostra)", "MSAA 4x")) -> None:
  x, y, cw, ch = box
  save(row(label(crop_zoom(a, x, y, cw, ch, 4), texts[0]),
           label(crop_zoom(b, x, y, cw, ch, 4), texts[1])), name)


def fig_sombras () -> None:
  w = simulate(6.0)
  view = dict(target=(0.2, 0.3, -2.8), yaw=-2.5, pitch=0.75, distance=3.4)
  imgs = []
  for txt, st in (("sem sombra", Settings(shadows=False)), ("sem filtro", Settings(pcf_radius=0)),
                  ("PCF 3x3", Settings(pcf_radius=1)), ("PCF 5x5", Settings(pcf_radius=2))):
    imgs.append(label(render(w, st, size=(640, 480), **view), txt))
  save(np.concatenate([row(imgs[0], imgs[1]), np.full((6, 1286, 3), 255, np.uint8), row(imgs[2], imgs[3])]),
       "sombras")
  full = render(w, Settings(pcf_radius=0), **view)
  pcf = render(w, Settings(pcf_radius=2), **view)
  return full, pcf


def fig_espelho () -> None:
  w = simulate(1.3)
  view = dict(target=(-1.3, 0.4, 0.5), yaw=0.35, pitch=0.30, distance=4.6)
  save(row(label(render(w, Settings(reflection=False), size=(640, 480), **view), "espelho desligado"),
           label(render(w, Settings(reflection=True), size=(640, 480), **view), "reflexao planar com stencil")),
       "espelho")
  save(render(w, **view), "espelho_grande")


def fig_ambiente () -> None:
  w = simulate(6.0)
  view = dict(target=(-0.7, 0.8, -2.5), yaw=0.2, pitch=0.25, distance=2.6)
  save(row(label(render(w, Settings(env_reflection=False), size=(640, 480), **view), "sem reflexao de ambiente"),
           label(render(w, Settings(env_reflection=True), size=(640, 480), **view), "com reflexao de ambiente")),
       "ambiente")


def _lamp_strip (hop: int, us: list[float], name: str, yaw_off: float, height: float) -> None:
  w = World()
  lamp = w.lamp
  while lamp.hop < hop:
    w.update(1.0 / 120.0)
  p = (lamp.p0 + lamp.p1) / 2
  view = dict(target=(p[0], height, p[2]), distance=3.6 if height < 1.0 else 4.3, pitch=0.12, yaw=lamp.yaw1 + yaw_off)
  imgs = []
  for u in us:
    while lamp.hop == hop and lamp.u < u:
      w.update(1.0 / 480.0)
    imgs.append(label(render(w, size=(360, 440), **view), f"u = {u:.2f}"))
  save(row(*imgs, gap=4), name)


def fig_luminaria () -> None:
  _lamp_strip(1, [0.0, 0.28, 0.38, 0.50, 0.64, 0.78, 0.88], "salto", -1.57, 0.7)
  _lamp_strip(3, [0.0, 0.30, 0.40, 0.48, 0.56, 0.64, 0.80], "pirueta", 1.7, 1.3)


def fig_piscina () -> None:
  view = dict(target=(2.3, 0.3, -0.9), yaw=0.3, pitch=0.55, distance=3.3)
  imgs = []
  for t in (0.0, 0.35, 0.8, 3.0):
    w = simulate(t, lamp=False)
    imgs.append(label(render(w, size=(480, 400), **view), f"t = {t:.2f} s"))
  save(row(*imgs, gap=4), "piscina_queda")
  # a pirueta termina ao lado da piscina
  w = World()
  while not (w.lamp.hop == 4 and w.lamp.u > 0.0):
    w.update(1.0 / 60.0)
  imgs = []
  view2 = dict(target=(1.6, 0.4, -1.1), yaw=0.15, pitch=0.42, distance=4.2)
  for k in range(4):
    imgs.append(label(render(w, size=(480, 400), **view2), f"+{k * 0.25:.2f} s"))
    for _ in range(15):
      w.update(1.0 / 60.0)
  save(row(*imgs, gap=4), "piscina_impacto")


def fig_camera_luminaria () -> None:
  w = simulate(9.0)
  w.follow_lamp = True
  save(render(w), "camera_luminaria")


SHADOW_CROP = (420, 380, 240, 160)

FIGS = ["visao_geral", "msaa", "sombras", "espelho", "ambiente", "luminaria", "piscina", "camera_luminaria"]


def main () -> None:
  os.makedirs(OUT, exist_ok=True)
  only = set(sys.argv[1:]) or set(FIGS)
  if "visao_geral" in only:
    fig_visao_geral()
  if "msaa" in only:
    a, b = fig_msaa()
    fig_crops(a, b, (560, 230, 220, 150), "msaa_zoom_luminaria")
    fig_crops(a, b, (840, 380, 220, 150), "msaa_zoom_piscina")
  if "sombras" in only:
    full, pcf = fig_sombras()
    save(pcf, "sombras_cena")
    fig_crops(full, pcf, SHADOW_CROP, "sombras_zoom", ("sem filtro", "PCF 5x5"))
  if "espelho" in only:
    fig_espelho()
  if "ambiente" in only:
    fig_ambiente()
  if "luminaria" in only:
    fig_luminaria()
  if "piscina" in only:
    fig_piscina()
  if "camera_luminaria" in only:
    fig_camera_luminaria()


if __name__ == "__main__":
  main()
