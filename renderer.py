# Passada de sombra e passada principal. Na principal: espelho no stencil,
# cena refletida onde stencil == 1, espelho transparente, resto da cena.

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import wgpu

import mathx as mx
from environment import Environment
from material import KIND_FLOOR, KIND_MIRROR, Material
from meshes import VERTEX_LAYOUT, Mesh

HERE = os.path.dirname(os.path.abspath(__file__))
SHADER = os.path.join(HERE, "shaders", "scene.wgsl")

DEPTH_FORMAT = "depth24plus-stencil8"
SHADOW_SIZE = 2048
MAX_OBJECTS = 512

OBJECT_DTYPE = np.dtype([
  ("model", np.float32, (4, 4)), ("normal", np.float32, (4, 4)),
  ("color", np.float32, 4), ("material", np.float32, 4), ("extra", np.float32, 4),
])
FRAME_FLOATS = 4 * 16 + 15 * 4  # 4 mat4 + 15 vec4, na ordem de Frame em scene.wgsl


@dataclass
class DrawItem:
  mesh: str
  model: np.ndarray
  material: Material


@dataclass
class Settings:
  msaa: int = 4
  shadows: bool = True
  pcf_radius: int = 2        # 0: sem filtro, 1: 3x3, 2: 5x5
  reflection: bool = True    # espelho planar com stencil
  env_reflection: bool = True
  shadow_bias: float = 0.0006


@dataclass
class FrameData:
  view: np.ndarray
  proj: np.ndarray
  eye: np.ndarray
  items: list[DrawItem]
  light_pos: np.ndarray
  light_color: np.ndarray
  light_view_proj: np.ndarray
  lamp_pos: np.ndarray
  lamp_dir: np.ndarray
  lamp_color: np.ndarray
  lamp_cos: tuple[float, float]
  fill_pos: list[np.ndarray]
  fill_color: list[np.ndarray]
  ambient: np.ndarray
  fog: np.ndarray
  mirror_rect: tuple[float, float, float, float]
  time: float = 0.0
  settings: Settings = field(default_factory=Settings)


def _stencil (compare: str, pass_op: str = "keep") -> dict:
  return {"compare": compare, "fail_op": "keep", "depth_fail_op": "keep", "pass_op": pass_op}


class Renderer:
  def __init__ (self, device: wgpu.GPUDevice, meshes: dict[str, Mesh], env: Environment) -> None:
    self.device = device
    self.meshes = meshes
    self.env = env
    with open(SHADER, encoding="utf-8") as f:
      self.module = device.create_shader_module(code=f.read())

    vf = wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT
    self.bgl_frame = device.create_bind_group_layout(entries=[
      {"binding": 0, "visibility": vf, "buffer": {"type": "uniform"}},
      {"binding": 1, "visibility": vf, "buffer": {"type": "read-only-storage"}},
    ])
    fs = wgpu.ShaderStage.FRAGMENT
    self.bgl_res = device.create_bind_group_layout(entries=[
      {"binding": 0, "visibility": fs, "texture": {"sample_type": "depth", "view_dimension": "2d"}},
      {"binding": 1, "visibility": fs, "sampler": {"type": "comparison"}},
      {"binding": 2, "visibility": fs, "texture": {"sample_type": "float", "view_dimension": "cube"}},
      {"binding": 3, "visibility": fs, "sampler": {"type": "filtering"}},
    ])
    self.layout_main = device.create_pipeline_layout(bind_group_layouts=[self.bgl_frame, self.bgl_res])
    self.layout_shadow = device.create_pipeline_layout(bind_group_layouts=[self.bgl_frame])

    usage = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
    self.frame_buf = device.create_buffer(size=FRAME_FLOATS * 4, usage=usage)
    self.frame_refl_buf = device.create_buffer(size=FRAME_FLOATS * 4, usage=usage)
    self.object_buf = device.create_buffer(size=MAX_OBJECTS * OBJECT_DTYPE.itemsize,
                                           usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)
    self.objects = np.zeros(MAX_OBJECTS, dtype=OBJECT_DTYPE)

    self.shadow_tex = device.create_texture(
      size=(SHADOW_SIZE, SHADOW_SIZE, 1), format="depth32float",
      usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.TEXTURE_BINDING)
    self.shadow_view = self.shadow_tex.create_view()
    self.shadow_sampler = device.create_sampler(
      mag_filter="linear", min_filter="linear", compare="less",
      address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge")

    def frame_group (buf):
      return device.create_bind_group(layout=self.bgl_frame, entries=[
        {"binding": 0, "resource": {"buffer": buf}},
        {"binding": 1, "resource": {"buffer": self.object_buf}},
      ])
    self.bg_frame = frame_group(self.frame_buf)
    self.bg_frame_refl = frame_group(self.frame_refl_buf)
    self.bg_res = device.create_bind_group(layout=self.bgl_res, entries=[
      {"binding": 0, "resource": self.shadow_view},
      {"binding": 1, "resource": self.shadow_sampler},
      {"binding": 2, "resource": env.view},
      {"binding": 3, "resource": env.sampler},
    ])

    self.shadow_pipeline = device.create_render_pipeline(
      layout=self.layout_shadow,
      vertex={"module": self.module, "entry_point": "vs_shadow", "buffers": [VERTEX_LAYOUT]},
      primitive={"topology": "triangle-list", "cull_mode": "none"},
      depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less",
                     "depth_bias": 2, "depth_bias_slope_scale": 2.0, "depth_bias_clamp": 0.0},
      multisample={"count": 1},
    )
    self._pipelines: dict[tuple[str, int], dict[str, wgpu.GPURenderPipeline]] = {}
    self._targets: dict[tuple, tuple] = {}

    self.timing = "timestamp-query" in device.features
    if self.timing:
      self.query_set = device.create_query_set(type="timestamp", count=4)
      self.query_buf = device.create_buffer(size=32, usage=wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC)
    self.gpu_times = (0.0, 0.0)  # ms: sombra, principal

  def _pipeline (self, fmt: str, samples: int, vs: str, fs: str, *, cull: str = "back", front: str = "ccw",
                 depth_write: bool = True, depth_compare: str = "less", stencil: dict | None = None,
                 blend: dict | None = None, write_mask: int = wgpu.ColorWrite.ALL,
                 buffers: bool = True) -> wgpu.GPURenderPipeline:
    st = stencil or _stencil("always")
    return self.device.create_render_pipeline(
      layout=self.layout_main,
      vertex={"module": self.module, "entry_point": vs, "buffers": [VERTEX_LAYOUT] if buffers else []},
      primitive={"topology": "triangle-list", "front_face": front, "cull_mode": cull},
      depth_stencil={"format": DEPTH_FORMAT, "depth_write_enabled": depth_write, "depth_compare": depth_compare,
                     "stencil_front": st, "stencil_back": st,
                     "stencil_read_mask": 0xFF, "stencil_write_mask": 0xFF},
      multisample={"count": samples},
      fragment={"module": self.module, "entry_point": fs,
                "targets": [{"format": fmt, "blend": blend, "write_mask": write_mask}]},
    )

  def pipelines (self, fmt: str, samples: int) -> dict[str, wgpu.GPURenderPipeline]:
    key = (fmt, samples)
    if key not in self._pipelines:
      alpha = {"color": {"src_factor": "src-alpha", "dst_factor": "one-minus-src-alpha", "operation": "add"},
               "alpha": {"src_factor": "one", "dst_factor": "zero", "operation": "add"}}
      p = lambda *a, **k: self._pipeline(fmt, samples, *a, **k)
      self._pipelines[key] = {
        "opaque": p("vs_main", "fs_main"),
        "sky": p("vs_sky", "fs_sky", cull="none", depth_write=False, depth_compare="less-equal", buffers=False),
        "mirror_stencil": p("vs_main", "fs_main", depth_write=False, stencil=_stencil("always", "replace"),
                            write_mask=0),
        # a reflexao inverte a orientacao dos triangulos
        "reflected": p("vs_main", "fs_main", front="cw", stencil=_stencil("equal")),
        "sky_reflected": p("vs_sky", "fs_sky", cull="none", depth_write=False, depth_compare="less-equal",
                           stencil=_stencil("equal"), buffers=False),
        "mirror_blend": p("vs_main", "fs_main", blend=alpha),
      }
    return self._pipelines[key]

  def _targets_for (self, size: tuple[int, int], fmt: str, samples: int):
    key = (size, fmt, samples)
    if key not in self._targets:
      self._targets.clear()
      usage = wgpu.TextureUsage.RENDER_ATTACHMENT
      color = None
      if samples > 1:
        color = self.device.create_texture(size=(*size, 1), format=fmt, sample_count=samples, usage=usage).create_view()
      depth = self.device.create_texture(size=(*size, 1), format=DEPTH_FORMAT, sample_count=samples,
                                         usage=usage).create_view()
      self._targets[key] = (color, depth)
    return self._targets[key]

  def _upload (self, fd: FrameData) -> dict[str, list[tuple[Mesh, int, int]]]:
    groups: dict[str, list[DrawItem]] = {"opaque": [], "floor": [], "mirror": []}
    for it in fd.items:
      if it.material.kind == KIND_FLOOR:
        groups["floor"].append(it)
      elif it.material.kind == KIND_MIRROR:
        groups["mirror"].append(it)
      else:
        groups["opaque"].append(it)
    # mesma malha em sequencia vira um draw instanciado
    groups["opaque"].sort(key=lambda it: it.mesh)

    runs: dict[str, list[tuple[Mesh, int, int]]] = {}
    k = 0
    for name, items in groups.items():
      runs[name] = []
      for it in items:
        m = it.material
        obj = self.objects[k]
        obj["model"] = mx.as_gpu(it.model)
        obj["normal"] = mx.as_gpu(mx.normal_matrix(it.model))
        # sRGB -> linear
        obj["color"] = (*(c ** 2.2 for c in m.color), 1.0)
        obj["material"] = (m.spec, m.shininess, m.env, m.emissive)
        obj["extra"] = (m.kind, 0.0, 0.0, 0.0)
        mesh = self.meshes[it.mesh]
        if runs[name] and runs[name][-1][0] is mesh:
          mesh_, first, count = runs[name][-1]
          runs[name][-1] = (mesh, first, count + 1)
        else:
          runs[name].append((mesh, k, 1))
        k += 1
    self.device.queue.write_buffer(self.object_buf, 0, self.objects[:k].tobytes())

    s = fd.settings
    vp = fd.proj @ fd.view
    base = {
      "view_proj": vp, "light_view_proj": fd.light_view_proj, "inv_view_proj": np.linalg.inv(vp),
    }
    vecs = [
      (*fd.eye, 1.0), (*fd.light_pos, 1.0), (*fd.light_color, 1.0),
      (*fd.lamp_pos, 1.0), (*fd.lamp_dir, fd.lamp_cos[0]), (*fd.lamp_color, fd.lamp_cos[1]),
      (*fd.fill_pos[0], 1.0), (*fd.fill_pos[1], 1.0), (*fd.fill_color[0], 1.0), (*fd.fill_color[1], 1.0),
      (*fd.ambient, 1.0),
      (1.0 if s.shadows else 0.0, float(s.pcf_radius), s.shadow_bias, 1.0 / SHADOW_SIZE),
      fd.mirror_rect, (*fd.fog,),
      (fd.time, 1.0 if s.env_reflection else 0.0, 0.0, 0.0),
    ]

    def pack (reflect: np.ndarray, eye) -> bytes:
      mats = [base["view_proj"], reflect, base["light_view_proj"], base["inv_view_proj"]]
      v = list(vecs)
      v[0] = (*eye, 1.0)
      arr = np.concatenate([np.concatenate([mx.as_gpu(m).ravel() for m in mats]),
                            np.array(v, dtype=np.float32).ravel()]).astype(np.float32)
      assert arr.size == FRAME_FLOATS, arr.size
      return arr.tobytes()

    self.device.queue.write_buffer(self.frame_buf, 0, pack(mx.identity(), fd.eye))
    mirrored_eye = fd.eye * np.array((1.0, -1.0, 1.0))
    self.device.queue.write_buffer(self.frame_refl_buf, 0, pack(mx.mirror_y(), mirrored_eye))
    return runs

  @staticmethod
  def _draw_runs (rpass, runs) -> None:
    for mesh, first, count in runs:
      mesh.bind(rpass)
      rpass.draw_indexed(mesh.count, count, 0, 0, first)

  def render (self, target: wgpu.GPUTexture, fd: FrameData, read_timing: bool = False) -> None:
    s = fd.settings
    fmt = target.format
    size = (target.width, target.height)
    pipes = self.pipelines(fmt, s.msaa)
    msaa_view, depth_view = self._targets_for(size, fmt, s.msaa)
    runs = self._upload(fd)
    enc = self.device.create_command_encoder()

    def ts (i: int) -> dict | None:
      if not self.timing:
        return None
      return {"query_set": self.query_set, "beginning_of_pass_write_index": i, "end_of_pass_write_index": i + 1}

    shadow_pass = enc.begin_render_pass(
      color_attachments=[],
      depth_stencil_attachment={"view": self.shadow_view, "depth_clear_value": 1.0,
                                "depth_load_op": "clear", "depth_store_op": "store"},
      timestamp_writes=ts(0))
    if s.shadows:
      shadow_pass.set_pipeline(self.shadow_pipeline)
      shadow_pass.set_bind_group(0, self.bg_frame)
      self._draw_runs(shadow_pass, runs["opaque"])
    shadow_pass.end()

    out_view = target.create_view()
    color_att = {"view": msaa_view or out_view, "resolve_target": out_view if msaa_view else None,
                 "clear_value": (0, 0, 0, 1), "load_op": "clear",
                 "store_op": "discard" if msaa_view else "store"}
    rp = enc.begin_render_pass(
      color_attachments=[color_att],
      depth_stencil_attachment={"view": depth_view, "depth_clear_value": 1.0, "depth_load_op": "clear",
                                "depth_store_op": "discard", "stencil_clear_value": 0,
                                "stencil_load_op": "clear", "stencil_store_op": "discard"},
      timestamp_writes=ts(2))
    rp.set_bind_group(1, self.bg_res)
    if s.reflection:
      rp.set_stencil_reference(1)
      rp.set_pipeline(pipes["mirror_stencil"])
      rp.set_bind_group(0, self.bg_frame)
      self._draw_runs(rp, runs["mirror"])

      rp.set_pipeline(pipes["reflected"])
      rp.set_bind_group(0, self.bg_frame_refl)
      self._draw_runs(rp, runs["opaque"])
      rp.set_pipeline(pipes["sky_reflected"])
      rp.draw(3)

      rp.set_pipeline(pipes["mirror_blend"])
      rp.set_bind_group(0, self.bg_frame)
      self._draw_runs(rp, runs["mirror"])
    else:
      rp.set_pipeline(pipes["opaque"])
      rp.set_bind_group(0, self.bg_frame)
      self._draw_runs(rp, runs["mirror"])

    rp.set_pipeline(pipes["opaque"])
    rp.set_bind_group(0, self.bg_frame)
    self._draw_runs(rp, runs["floor"])
    self._draw_runs(rp, runs["opaque"])
    rp.set_pipeline(pipes["sky"])
    rp.draw(3)
    rp.end()

    if self.timing:
      enc.resolve_query_set(self.query_set, 0, 4, self.query_buf, 0)
    self.device.queue.submit([enc.finish()])
    if self.timing and read_timing:
      t = np.frombuffer(self.device.queue.read_buffer(self.query_buf), dtype=np.uint64).astype(np.float64)
      self.gpu_times = ((t[1] - t[0]) * 1e-6, (t[3] - t[2]) * 1e-6)
