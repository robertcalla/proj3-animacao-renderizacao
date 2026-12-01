// Na passada refletida so a projecao usa frame.reflect; a luz e calculada
// com a geometria real.

struct Frame {
  view_proj: mat4x4<f32>,
  reflect: mat4x4<f32>,
  light_view_proj: mat4x4<f32>,
  inv_view_proj: mat4x4<f32>,
  camera_pos: vec4<f32>,
  light_pos: vec4<f32>,
  light_color: vec4<f32>,
  lamp_pos: vec4<f32>,
  lamp_dir: vec4<f32>,      // w: cosseno do angulo externo
  lamp_color: vec4<f32>,    // w: cosseno do angulo interno
  fill_pos: array<vec4<f32>, 2>,
  fill_color: array<vec4<f32>, 2>,
  ambient: vec4<f32>,
  shadow: vec4<f32>,        // x: ligada, y: raio do PCF, z: bias, w: tamanho do texel
  mirror: vec4<f32>,        // retangulo do espelho: x0, z0, x1, z1
  fog: vec4<f32>,           // rgb: cor, w: densidade
  misc: vec4<f32>,          // x: tempo, y: reflexao de ambiente ligada
}

struct Object {
  model: mat4x4<f32>,
  normal: mat4x4<f32>,
  color: vec4<f32>,
  material: vec4<f32>,      // especular, brilho, ambiente, emissao
  extra: vec4<f32>,         // x: 0 comum, 1 chao, 2 espelho
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> objects: array<Object>;

@group(1) @binding(0) var shadow_map: texture_depth_2d;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;
@group(1) @binding(2) var env_map: texture_cube<f32>;
@group(1) @binding(3) var env_sampler: sampler;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) @interpolate(flat) inst: u32,
}

@vertex
fn vs_main (@builtin(instance_index) ii: u32,
            @location(0) pos: vec3<f32>,
            @location(1) nrm: vec3<f32>,
            @location(2) uv: vec2<f32>) -> VertexOutput {
  let o = objects[ii];
  let wp = o.model * vec4<f32>(pos, 1.0);
  var out: VertexOutput;
  out.world = wp.xyz;
  out.normal = (o.normal * vec4<f32>(nrm, 0.0)).xyz;
  out.uv = uv;
  out.inst = ii;
  out.position = frame.view_proj * frame.reflect * wp;
  return out;
}

@vertex
fn vs_shadow (@builtin(instance_index) ii: u32,
              @location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
  return frame.light_view_proj * objects[ii].model * vec4<f32>(pos, 1.0);
}


fn shadow_factor (world: vec3<f32>, n: vec3<f32>) -> f32 {
  if (frame.shadow.x < 0.5) {
    return 1.0;
  }
  // normal offset contra shadow acne
  let p = frame.light_view_proj * vec4<f32>(world + n * 0.015, 1.0);
  let ndc = p.xyz / p.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0) {
    return 1.0;
  }
  let depth = ndc.z - frame.shadow.z;
  let r = i32(frame.shadow.y);
  var sum = 0.0;
  for (var i = -r; i <= r; i++) {
    for (var j = -r; j <= r; j++) {
      let off = vec2<f32>(f32(i), f32(j)) * frame.shadow.w;
      // cada amostra ja compara 2x2 texels
      sum += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + off, depth);
    }
  }
  let k = f32(2 * r + 1);
  return sum / (k * k);
}


fn tonemap (x: vec3<f32>) -> vec3<f32> {
  // ACES (Narkowicz) e gama 2.2
  let c = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
  return pow(c, vec3<f32>(1.0 / 2.2));
}

fn checker (p: vec2<f32>, w: vec2<f32>) -> f32 {
  // xadrez com filtro de caixa
  let s = p * 2.0;  // ladrilhos de 0.5 m
  let fw = max(w * 2.0, vec2<f32>(1e-4));
  let i = 2.0 * (abs(fract((s - 0.5 * fw) * 0.5) - 0.5) - abs(fract((s + 0.5 * fw) * 0.5) - 0.5)) / fw;
  return 0.5 - 0.5 * i.x * i.y;
}

fn blinn (n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, albedo: vec3<f32>, spec: f32, shin: f32) -> vec3<f32> {
  let ndl = max(dot(n, l), 0.0);
  let h = normalize(l + v);
  let s = select(0.0, spec * pow(max(dot(n, h), 0.0), shin), ndl > 0.0);
  return albedo * ndl + vec3<f32>(s);
}


@fragment
fn fs_main (in: VertexOutput, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  let o = objects[in.inst];
  let kind = o.extra.x;
  // derivada antes de qualquer desvio
  let fw = fwidth(in.world.xz);

  var albedo = o.color.rgb;
  if (kind > 0.5 && kind < 1.5) {
    // o espelho e desenhado a parte
    let m = frame.mirror;
    if (in.world.x > m.x && in.world.x < m.z && in.world.z > m.y && in.world.z < m.w) {
      discard;
    }
    let c = checker(in.world.xz, fw);
    albedo = mix(vec3<f32>(0.62, 0.58, 0.52), vec3<f32>(0.20, 0.19, 0.18), c);
  }

  var n = normalize(in.normal);
  if (!front) {
    n = -n;
  }
  let to_eye = frame.camera_pos.xyz - in.world;
  let v = normalize(to_eye);
  let spec = o.material.x;
  let shin = o.material.y;

  let sky = frame.ambient.rgb;
  let ground = vec3<f32>(0.20, 0.18, 0.16) * frame.ambient.w;
  var color = albedo * mix(ground, sky, 0.5 + 0.5 * n.y);

  let lv = frame.light_pos.xyz - in.world;
  let ld = length(lv);
  let l = lv / ld;
  let att = 1.0 / (1.0 + 0.004 * ld * ld);
  let sh = shadow_factor(in.world, n);
  color += sh * att * frame.light_color.rgb * blinn(n, v, l, albedo, spec, shin);

  let sv = frame.lamp_pos.xyz - in.world;
  let sd = length(sv);
  let sl = sv / sd;
  let cone = smoothstep(frame.lamp_dir.w, frame.lamp_color.w, dot(-sl, frame.lamp_dir.xyz));
  color += cone / (1.0 + 0.5 * sd * sd) * frame.lamp_color.rgb * blinn(n, v, sl, albedo, spec, shin);

  for (var k = 0; k < 2; k++) {
    let fv = frame.fill_pos[k].xyz - in.world;
    let fd = length(fv);
    color += frame.fill_color[k].rgb / (1.0 + 0.6 * fd * fd) * blinn(n, v, fv / fd, albedo, spec, shin);
  }

  let r = reflect(-v, n);
  let env = textureSampleLevel(env_map, env_sampler, r, 0.0).rgb;
  let k_env = o.material.z * frame.misc.y;
  color = mix(color, env * (0.35 + 0.65 * albedo), k_env);

  color += albedo * o.material.w;

  var alpha = 1.0;
  if (kind > 1.5) {
    // Schlick
    let cos_t = clamp(dot(n, v), 0.0, 1.0);
    let refl = 0.72 + 0.28 * pow(1.0 - cos_t, 5.0);
    alpha = 1.0 - refl;
  }

  let dist = length(to_eye);
  let f = exp(-pow(frame.fog.w * dist, 2.0));
  color = mix(frame.fog.rgb, color, f);
  return vec4<f32>(tonemap(color), alpha);
}


struct SkyOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) ndc: vec2<f32>,
}

@vertex
fn vs_sky (@builtin(vertex_index) vi: u32) -> SkyOutput {
  // triangulo cobrindo a tela, z = 1
  let xy = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
  var out: SkyOutput;
  out.position = vec4<f32>(xy, 1.0, 1.0);
  out.ndc = xy;
  return out;
}

@fragment
fn fs_sky (in: SkyOutput) -> @location(0) vec4<f32> {
  let pn = frame.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
  let pf = frame.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
  var d = pf.xyz / pf.w - pn.xyz / pn.w;
  d = (frame.reflect * vec4<f32>(d, 0.0)).xyz;
  let c = textureSampleLevel(env_map, env_sampler, normalize(d), 0.0).rgb;
  return vec4<f32>(tonemap(c), 1.0);
}
