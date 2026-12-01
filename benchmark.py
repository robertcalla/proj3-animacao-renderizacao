# python benchmark.py
# tempo de GPU por timestamp query; o de CPU inclui a espera pela GPU

from __future__ import annotations

import json
import os
import time

import numpy as np

from app import create_device, create_renderer, offscreen_target
from ballpit import BallPit
from renderer import Settings
from world import World

FRAMES = 300
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "desempenho.json")

CONFIGS = [
  ("basica (sem sombra, sem espelho)", Settings(msaa=1, shadows=False, reflection=False)),
  ("+ MSAA 4x", Settings(msaa=4, shadows=False, reflection=False)),
  ("sombra sem filtro", Settings(msaa=1, shadows=True, pcf_radius=0, reflection=False)),
  ("sombra PCF 3x3", Settings(msaa=1, shadows=True, pcf_radius=1, reflection=False)),
  ("sombra PCF 5x5", Settings(msaa=1, shadows=True, pcf_radius=2, reflection=False)),
  ("espelho (stencil)", Settings(msaa=1, shadows=False, reflection=True)),
  ("tudo, sem MSAA", Settings(msaa=1)),
  ("tudo, com MSAA 4x", Settings(msaa=4)),
]


def bench_render (device, renderer, world: World, size: tuple[int, int], rounds: int = 4) -> list[dict]:
  # a GPU do notebook muda de clock com a carga, por isso as rodadas intercaladas
  tex = offscreen_target(device, *size)
  fd = world.frame_data(size[0] / size[1], Settings())
  t_end = time.perf_counter() + 3.0
  while time.perf_counter() < t_end:  # aquecimento
    renderer.render(tex, fd)
  samples = {name: {"shadow": [], "main": [], "cpu": []} for name, _ in CONFIGS}
  for _ in range(rounds):
    for name, st in CONFIGS:
      fd.settings = st
      for _ in range(10):
        renderer.render(tex, fd, read_timing=True)
      sh, mn, cpu = [], [], []
      for _ in range(FRAMES // rounds):
        t0 = time.perf_counter()
        renderer.render(tex, fd, read_timing=True)
        cpu.append((time.perf_counter() - t0) * 1e3)
        sh.append(renderer.gpu_times[0])
        mn.append(renderer.gpu_times[1])
      d = samples[name]
      d["shadow"].append(np.median(sh))
      d["main"].append(np.median(mn))
      d["cpu"].append(np.median(cpu))
  results = []
  for name, st in CONFIGS:
    d = samples[name]
    r = {"config": name, "size": f"{size[0]}x{size[1]}",
         "gpu_shadow_ms": float(min(d["shadow"])) if st.shadows else 0.0,
         "gpu_main_ms": float(min(d["main"])), "cpu_ms": float(min(d["cpu"]))}
    r["gpu_total_ms"] = r["gpu_shadow_ms"] + r["gpu_main_ms"]
    results.append(r)
    print(f"{r['size']:>10} {name:36s} sombra {r['gpu_shadow_ms']:.3f}  principal {r['gpu_main_ms']:.3f}"
          f"  gpu {r['gpu_total_ms']:.3f}  cpu {r['cpu_ms']:.2f} ms")
  return results


def bench_physics () -> list[dict]:
  out = []
  for n in (10, 25, 50, 100, 200):
    pit = BallPit(n=n, half=0.85 * max(1.0, (n / 50) ** 0.5))
    for _ in range(120):  # deixa as bolas cairem e se acomodarem
      pit.step(1 / 60)
    t0 = time.perf_counter()
    steps = 200
    for _ in range(steps):
      pit.step(1 / 60)
    ms = (time.perf_counter() - t0) * 1e3 / steps
    out.append({"n": n, "ms_per_frame": ms})
    print(f"fisica n={n:4d}: {ms:.3f} ms por quadro (4 sub-passos x 2 iteracoes)")
  return out


def main () -> None:
  device = create_device()
  renderer = create_renderer(device)
  if not renderer.timing:
    print("aviso: adaptador sem timestamp-query; so o tempo de CPU e valido")
  world = World()
  for _ in range(360):
    world.update(1 / 60)
  data = {"adapter": device.adapter.info["device"], "render": [], "physics": bench_physics()}
  for size in ((1280, 720), (1920, 1080), (3840, 2160)):
    data["render"] += bench_render(device, renderer, world, size)
  os.makedirs(os.path.dirname(OUT), exist_ok=True)
  with open(OUT, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)
  print("salvo", os.path.relpath(OUT))


if __name__ == "__main__":
  main()
