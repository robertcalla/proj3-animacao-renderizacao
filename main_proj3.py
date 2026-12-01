# INF1761 - Projeto 3

from __future__ import annotations

import os
import time

from app import create_device, create_renderer
from renderer import Settings
from world import World

DEBUG = bool(os.environ.get("PROJ3_DEBUG"))

HELP = """controles:
  botao esquerdo + arrasto  gira a camera
  botao direito + arrasto   desloca a camera
  roda do mouse             zoom
  v  camera orbital / camera que segue a luminaria
  m  MSAA 4x liga/desliga
  s  sombras liga/desliga
  p  filtro PCF: sem filtro, 3x3, 5x5
  e  espelho (reflexao planar) liga/desliga
  n  reflexao de ambiente liga/desliga
  l  pausa a luminaria
  b  pausa a piscina de bolas
  espaco  joga as bolas para cima
  r  recomeca a simulacao das bolas
  c  volta a camera inicial
  q  sai"""


class App:
  def __init__ (self) -> None:
    from rendercanvas.glfw import RenderCanvas, loop
    self.loop = loop
    self.canvas = RenderCanvas(size=(1280, 720), title="projeto 3", update_mode="continuous", max_fps=144,
                               vsync=False)
    self.device = create_device()
    self.context = self.canvas.get_context("wgpu")
    self.format = self.context.get_preferred_format(self.device.adapter)
    self.context.configure(device=self.device, format=self.format)
    self.renderer = create_renderer(self.device)
    self.world = World()
    self.settings = Settings()
    self.drag = {"button": 0, "x": 0.0, "y": 0.0}
    self.last = time.perf_counter()
    self.fps_time = self.last
    self.fps_frames = 0
    self.fps = 0.0
    self.frame_ms = 0.0
    c = self.canvas
    c.add_event_handler(self.on_down, "pointer_down")
    c.add_event_handler(self.on_up, "pointer_up")
    c.add_event_handler(self.on_move, "pointer_move")
    c.add_event_handler(self.on_wheel, "wheel")
    c.add_event_handler(self.on_key, "key_down")
    c.request_draw(self.draw)
    print(HELP)

  def on_down (self, ev: dict) -> None:
    self.drag = {"button": ev["button"], "x": ev["x"], "y": ev["y"]}

  def on_up (self, ev: dict) -> None:
    self.drag["button"] = 0

  def on_move (self, ev: dict) -> None:
    b = self.drag["button"]
    if not b:
      return
    dx, dy = ev["x"] - self.drag["x"], ev["y"] - self.drag["y"]
    self.drag["x"], self.drag["y"] = ev["x"], ev["y"]
    cam = self.world.camera
    if b == 1:
      cam.orbit(dx, dy)
    elif b == 2:
      cam.pan(dx, dy, self.canvas.get_logical_size()[1])

  def on_wheel (self, ev: dict) -> None:
    self.world.camera.zoom(0.001 * ev["dy"])

  def on_key (self, ev: dict) -> None:
    k = ev["key"]
    s, w = self.settings, self.world
    if k == "q":
      self.canvas.close()
    elif k == "v":
      w.follow_lamp = not w.follow_lamp
    elif k == "m":
      s.msaa = 1 if s.msaa > 1 else 4
    elif k == "s":
      s.shadows = not s.shadows
    elif k == "p":
      s.pcf_radius = (s.pcf_radius + 1) % 3
    elif k == "e":
      s.reflection = not s.reflection
    elif k == "n":
      s.env_reflection = not s.env_reflection
    elif k == "l":
      w.animate_lamp = not w.animate_lamp
    elif k == "b":
      w.animate_pit = not w.animate_pit
    elif k == " ":
      w.pit.throw()
    elif k == "r":
      w.pit.reset()
    elif k == "c":
      w.camera.reset()
      w.follow_lamp = False

  def title (self) -> str:
    s = self.settings
    on = lambda b: "on" if b else "off"
    pcf = ("sem filtro", "3x3", "5x5")[s.pcf_radius]
    gpu = self.renderer.gpu_times
    return (f"projeto 3 | {self.fps:.0f} fps ({self.frame_ms:.2f} ms, gpu {gpu[0] + gpu[1]:.2f} ms)"
            f" | MSAA [m] {s.msaa}x | sombra [s] {on(s.shadows)} PCF [p] {pcf}"
            f" | espelho [e] {on(s.reflection)} | ambiente [n] {on(s.env_reflection)}"
            f" | fisica {self.world.physics_ms:.2f} ms")

  def draw (self) -> None:
    now = time.perf_counter()
    dt, self.last = now - self.last, now
    self.world.update(dt)
    target = self.context.get_current_texture()
    aspect = target.width / max(target.height, 1)
    self.fps_frames += 1
    timing = now - self.fps_time > 0.5
    self.renderer.render(target, self.world.frame_data(aspect, self.settings), read_timing=timing)
    if timing:
      self.fps = self.fps_frames / (now - self.fps_time)
      self.frame_ms = 1000.0 / max(self.fps, 1e-6)
      self.fps_time, self.fps_frames = now, 0
      self.canvas.set_title(self.title())
      if DEBUG:
        print(self.title(), flush=True)

  def run (self) -> None:
    self.loop.run()


if __name__ == "__main__":
  App().run()
