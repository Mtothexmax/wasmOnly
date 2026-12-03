// Forward PBR (GGX / Smith / Schlick): sun with cascaded shadow maps, clustered point + spot lights,
// hemispheric ambient, terrain splat shading, GPU grass entry points (vs_grass / fs_grass).
// Material maps: base colour, tangent-space normal map, height map (vertex displacement and/or
// parallax occlusion mapping). Tangent frames come from screen-space derivatives (no vertex
// tangents needed, works for every mesh). Water is its own shading mode (params.z == 3), drawn in
// the blend pass where it reads the opaque scene depth for depth colour and shore foam.

@group(0) @binding(2) var shadow_map: texture_depth_2d_array;
@group(0) @binding(6) var<storage, read> lights: array<Light>;
@group(0) @binding(7) var<storage, read> clusters: array<vec2u>;
@group(0) @binding(8) var<storage, read> light_indices: array<u32>;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(1) @binding(0) var base_tex: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var height_tex: texture_2d<f32>;

// Pipeline constant: false for the opaque pipelines, so they contain no `discard` and the GPU can
// reject hidden fragments before shading (early-Z). Mask (alpha-test) and UI materials use the
// pipelines with ALPHA_TEST = true.
override ALPHA_TEST: bool = true;
// Page URL ?pbr_lean=1 (A/B test): no parallax, studs, triplanar, clear coat / subsurface BRDF.
override LEAN: bool = false;

struct VsIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f, // sRGB bytes (Unorm8x4)
    @builtin(instance_index) inst: u32,
}

struct VsOut {
    // invariant: the depth prepass and the shading pass (depth equal) must compute bit-identical
    // positions although they are different pipelines
    @invariant @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) inst: u32,
    @location(4) color: vec4f, // linear vertex colour (white = none)
}

// Instance indirection: draw instance k reads the record in slot visible_ids[first_instance + k].
// Records keep a stable slot per entity (only changed ones are uploaded); the id lists are written
// per frame (opaque: by cull.wgsl on the GPU path).
@group(0) @binding(4) var<storage, read> visible_ids: array<u32>;

const PI: f32 = 3.14159265;

// --- Water waves (shared by vertex displacement and the fragment normal) ----------------------
// Eight Gerstner waves around a wind direction with deep-water dispersion (speed = sqrt(g k)):
// sharp crests and wide troughs (`chop` = horizontal displacement), analytic normal, crest height
// for foam and subsurface scattering. `fp` = world size of one pixel (fragment) or one vertex
// spacing (vertex): waves shorter than ~2 samples fade out (no aliasing on far or coarse water).
struct Wave {
    disp: vec3f,
    n: vec3f,
    crest: f32,
}

// Per-wave constants, evaluated when the shader is compiled: direction (wind angle 0.65 + spread),
// wave number, weight, sqrt(g * wave number) for the dispersion.
// Never index a let/var/const array with a runtime value in the engine's shaders: a PowerVR B-series
// driver (Android 10, Chrome 158) silently drops every draw whose shader does that. Use bit maths,
// select() or calls with constant indices instead (`node tools/shader-lint.mjs` checks it).
const WAVE_DIR = array<vec2f, 8>(
    vec2f(cos(0.65), sin(0.65)), vec2f(cos(1.07), sin(1.07)), vec2f(cos(0.10), sin(0.10)), vec2f(cos(1.70), sin(1.70)),
    vec2f(cos(-0.55), sin(-0.55)), vec2f(cos(0.87), sin(0.87)), vec2f(cos(0.35), sin(0.35)), vec2f(cos(2.75), sin(2.75)));
const WAVE_LEN = array<f32, 8>(1.0, 1.37, 1.83, 2.6, 3.4, 4.7, 6.3, 8.9);
const WAVE_WGT = array<f32, 8>(1.0, 0.72, 0.52, 0.36, 0.25, 0.17, 0.11, 0.07);
const WAVE_SPEED = array<f32, 8>(
    sqrt(9.81 * 1.0), sqrt(9.81 * 1.37), sqrt(9.81 * 1.83), sqrt(9.81 * 2.6),
    sqrt(9.81 * 3.4), sqrt(9.81 * 4.7), sqrt(9.81 * 6.3), sqrt(9.81 * 8.9));

// one Gerstner wave: displacement and its normal contribution (without the 1 in n.y)
fn gwave(p: vec2f, ts: f32, amp: f32, scale: f32, chop: f32, fp: f32, d: vec2f, len: f32, wgt: f32, speed: f32, k: f32) -> Wave {
    var o: Wave;
    o.disp = vec3f(0.0);
    o.n = vec3f(0.0);
    o.crest = 0.0;
    let f = len * scale;
    let a = amp * wgt * (1.0 - smoothstep(0.6, 2.2, f * fp));
    if (a <= 0.0) { return o; }
    let q = min(chop, 1.0 / (8.0 * f * a + 1e-5)); // no loops at the crests
    let ph = f * dot(d, p) - speed * ts + k * 1.7;
    let s = sin(ph);
    let c = cos(ph);
    o.disp = vec3f(d.x * q * a * c, a * s, d.y * q * a * c);
    o.n = vec3f(-d.x * f * a * c, -q * f * a * s, -d.y * f * a * c);
    return o;
}

fn gwave_add(a: Wave, b: Wave) -> Wave {
    var o: Wave;
    o.disp = a.disp + b.disp;
    o.n = a.n + b.n;
    o.crest = 0.0;
    return o;
}

fn gerstner(p: vec2f, t: f32, amp: f32, scale: f32, chop: f32, fp: f32) -> Wave {
    let ts = sqrt(scale) * t; // sqrt(g * len * scale) * t = WAVE_SPEED * sqrt(scale) * t
    // unrolled with constant indices (const-expressions): no runtime index into the const arrays
    var acc = gwave(p, ts, amp, scale, chop, fp, WAVE_DIR[0], WAVE_LEN[0], WAVE_WGT[0], WAVE_SPEED[0], 0.0);
    acc = gwave_add(acc, gwave(p, ts, amp, scale, chop, fp, WAVE_DIR[1], WAVE_LEN[1], WAVE_WGT[1], WAVE_SPEED[1], 1.0));
    acc = gwave_add(acc, gwave(p, ts, amp, scale, chop, fp, WAVE_DIR[2], WAVE_LEN[2], WAVE_WGT[2], WAVE_SPEED[2], 2.0));
    acc = gwave_add(acc, gwave(p, ts, amp, scale, chop, fp, WAVE_DIR[3], WAVE_LEN[3], WAVE_WGT[3], WAVE_SPEED[3], 3.0));
    acc = gwave_add(acc, gwave(p, ts, amp, scale, chop, fp, WAVE_DIR[4], WAVE_LEN[4], WAVE_WGT[4], WAVE_SPEED[4], 4.0));
    acc = gwave_add(acc, gwave(p, ts, amp, scale, chop, fp, WAVE_DIR[5], WAVE_LEN[5], WAVE_WGT[5], WAVE_SPEED[5], 5.0));
    acc = gwave_add(acc, gwave(p, ts, amp, scale, chop, fp, WAVE_DIR[6], WAVE_LEN[6], WAVE_WGT[6], WAVE_SPEED[6], 6.0));
    acc = gwave_add(acc, gwave(p, ts, amp, scale, chop, fp, WAVE_DIR[7], WAVE_LEN[7], WAVE_WGT[7], WAVE_SPEED[7], 7.0));
    let disp = acc.disp;
    var w: Wave;
    w.disp = disp;
    w.n = acc.n + vec3f(0.0, 1.0, 0.0);
    w.crest = disp.y / max(amp * 3.6, 1e-5);
    return w;
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let idx = visible_ids[v.inst];
    let inst = instances[idx];
    var local = v.pos;
    // Vertex displacement along the normal from the height map (needs a tessellated mesh).
    if (inst.maps.y != 0.0 && inst.params.z < 2.5 && inst.params.z >= 0.0) {
        let h = textureSampleLevel(height_tex, base_sampler, v.uv, 0.0).r;
        local += normalize(v.normal) * (h - 0.5) * inst.maps.y;
    }
    var world = inst.model * vec4f(local, 1.0);
    var normal = (inst.normal * vec4f(v.normal, 0.0)).xyz;
    // Material::bend: wind sway + lean away from the pushers, growing with the height above the origin
    if (inst.maps.w > 0.0 && inst.params.z >= 0.0 && inst.params.z < 2.5 && (g.push.x > 0.0 || dot(g.push.yz, g.push.yz) > 0.0)) {
        let base = inst.model[3].xyz;
        world = vec4f(world.xyz + bend_offset(base, max(world.y - base.y, 0.0), inst.maps.w), 1.0);
    }
    var uv = v.uv;
    if (inst.normal[2].w > 0.5) { // impostor card: faces the camera
        let iv = impostor_vertex(inst.model, v.pos, v.uv, inst.normal[2].w, g.camera_pos.xyz - inst.model[3].xyz);
        world = iv.world;
        normal = iv.normal;
        uv = iv.uv;
    }
    if (inst.params.z > 2.5) { // water: Gerstner waves in world space; uv = undisplaced world xz
        uv = world.xz;
        let spacing = max(inst.maps.x, length(world.xyz - g.camera_pos.xyz) * 0.025);
        let w = gerstner(world.xz, g.time.x, inst.maps.y, inst.maps.w, inst.maps.z, spacing);
        world = vec4f(world.xyz + w.disp, 1.0);
        normal = w.n;
    }
    var o: VsOut;
    o.clip = g.view_proj * world;
    o.world = world.xyz;
    o.normal = normal;
    o.uv = uv;
    o.inst = idx;
    let c = v.color.rgb;
    o.color = vec4f(c * (c * (c * 0.305306011 + 0.682171111) + 0.012522878), v.color.a); // sRGB -> linear
    return o;
}

fn d_ggx(n_h: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = n_h * n_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn v_smith(n_v: f32, n_l: f32, a: f32) -> f32 {
    let k = a * 0.5;
    let gv = n_v / (n_v * (1.0 - k) + k);
    let gl = n_l / (n_l * (1.0 - k) + k);
    return gv * gl / max(4.0 * n_v * n_l, 1e-4);
}

fn f_schlick(f0: vec3f, v_h: f32) -> vec3f {
    return f0 + (vec3f(1.0) - f0) * pow(1.0 - v_h, 5.0);
}

fn brdf(n: vec3f, v: vec3f, l: vec3f, albedo: vec3f, metallic: f32, rough: f32) -> vec3f {
    let h = normalize(v + l);
    let n_l = max(dot(n, l), 0.0);
    let n_v = max(dot(n, v), 1e-4);
    let n_h = max(dot(n, h), 0.0);
    let v_h = max(dot(v, h), 0.0);
    let a = rough * rough;
    let f0 = mix(vec3f(0.04), albedo, metallic);
    let f = f_schlick(f0, v_h);
    let spec = d_ggx(n_h, a) * v_smith(n_v, n_l, a) * f;
    let kd = (vec3f(1.0) - f) * (1.0 - metallic);
    return (kd * albedo / PI + spec) * n_l;
}

// brdf with Material::subsurface (wrap diffuse: wrap = sss / 2) and Material::clearcoat (second GGX
// lobe, F0 0.04, over the base, which loses what the coat reflects).
// coat_n: normal of the coat lobe (a surface shader may give a smooth coat over a bumpy base).
fn brdf_plastic(n: vec3f, coat_n: vec3f, v: vec3f, l: vec3f, albedo: vec3f, metallic: f32, rough: f32, sss: f32, coat: f32, coat_rough: f32) -> vec3f {
    let h = normalize(v + l);
    let nl_raw = dot(n, l);
    let n_l = max(nl_raw, 0.0);
    let wrap = sss * 0.5;
    let n_l_w = clamp((nl_raw + wrap) / (1.0 + wrap), 0.0, 1.0);
    let n_v = max(dot(n, v), 1e-4);
    let n_h = max(dot(n, h), 0.0);
    let v_h = max(dot(v, h), 0.0);
    let a = rough * rough;
    let f0 = mix(vec3f(0.04), albedo, metallic);
    let f = f_schlick(f0, v_h);
    let spec = d_ggx(n_h, a) * v_smith(n_v, n_l, a) * f;
    let kd = (vec3f(1.0) - f) * (1.0 - metallic);
    var c = kd * albedo / PI * n_l_w + spec * n_l;
    if (coat > 0.0) {
        let ac = coat_rough * coat_rough;
        let fc = f_schlick(vec3f(0.04), v_h).x * coat;
        let c_l = max(dot(coat_n, l), 0.0);
        let c_v = max(dot(coat_n, v), 1e-4);
        let c_h = max(dot(coat_n, h), 0.0);
        c = c * (1.0 - fc) + d_ggx(c_h, ac) * v_smith(c_v, c_l, ac) * fc * c_l;
    }
    return c;
}

// Cascaded shadow maps, 3x3 PCF. Written for the cheapest per-pixel path (the sun shadow was a third
// of the opaque pass on a PowerVR phone): one branch, no matrix, no loop, no texture query, 4 bilinear
// comparison taps per pixel (8 only inside a transition band).
// - Cascade: `t_k = clamp(vz * a_k + b_k)` runs 0..1 over the last 15% of cascade k (1 behind it, 0
//   before it; a_k, b_k from the CPU), so the sum over k is `cascade index + blend weight` towards
//   the next cascade. With `render {shadow_dither}` the weight becomes a per-pixel pick of one of the
//   two (interleaved gradient noise): no second lookup anywhere. The last cascade fades to lit.
// - Coordinates: three rows per (set, cascade) from the CPU take the world position to the texel
//   coordinate and the compare depth (uv flip, map size, half texel and depth bias folded in); the
//   previous set of a stepped sun (dithered in with weight shadow_sets.z for a few hundred ms) and a
//   stale cascade are just other indices of the same uniform arrays.
// - PCF: 3x3 bilinear comparison taps = a 4x4 texel footprint with the separable weights
//   (1-f, 1, 1, f). Two bilinear taps per axis reproduce exactly that (weights 2-f and 1+f, each
//   placed between its two texels: 1/(2-f) and 3 - 1/(1+f) texels from the first texel's centre),
//   so 4 taps give the same result as the 9 they replace; one vec4 reciprocal gives all positions.
// The taps are written out here, inside ONE function with ONE call site per entry point: PowerVR's
// Vulkan driver fails to build the pipeline (VK_ERROR_UNKNOWN) when a helper that samples is called
// from several places.
// Sun visibility: shadow map (if on) x blob shadows. Callers gate it with g.shadow_opts.w.
fn shadow_factor(world: vec3f, n: vec3f, frag: vec2f) -> f32 {
    var s = 1.0;
    if (g.counts.y == 1u) { s = shadow_map_factor(world, n, frag); }
    return s * blob_factor(world);
}

// Blob shadows (BlobShadow, baked / blob shadow modes): a soft disc where the point `height` above
// each blob centre projects along the sun onto the pixel's height (shifted away from the sun like a
// real shadow), fading with the depth below the centre.
fn blob_factor(world: vec3f) -> f32 {
    var s = 1.0;
    // one box test first: most pixels lie nowhere near a blob (PowerVR paid ~2-3 ms for the loop's
    // runtime-indexed uniform loads on every pixel)
    if (any(world < g.blob_min.xyz) || any(world > g.blob_max.xyz)) { return 1.0; }
    let count = u32(g.shadow_opts.z);
    let l = normalize(g.sun_dir.xyz);
    let lxz = l.xz / max(-l.y, 0.25); // horizontal shift per metre of drop (sun at least ~14 deg high)
    for (var i = 0u; i < count; i++) {
        let b = g.blobs[2u * i];
        let k = g.blobs[2u * i + 1u];
        let d = b.xyz - world; // d.y > 0: the pixel lies below the centre
        let c = d.xz + lxz * max(d.y + k.z, 0.0);
        let q = dot(c, c) / (b.w * b.w);
        // up to half the height above the centre still counts (grass blades, a pebble), fading out
        // to the height itself (the figure's own body stays lit)
        let hh = max(k.z, 0.2);
        if (q < 1.0 && d.y > -hh && d.y < k.y) {
            let r = 1.0 - smoothstep(0.3, 1.0, q);
            let below = 1.0 - clamp(d.y / k.y, 0.0, 1.0);
            let above = clamp((d.y + hh) * 2.0 / hh, 0.0, 1.0);
            s *= 1.0 - k.x * r * below * above;
        }
    }
    return s;
}

fn shadow_map_factor(world: vec3f, n: vec3f, frag: vec2f) -> f32 {
    let vz = dot(g.view_z.xyz, world) + g.view_z.w;
    let fade = clamp(vz * g.shadow_params.z + g.shadow_params.w, 0.0, 1.0);
    var s = 1.0;
    if (fade < 1.0 && g.shadow_opts.y > 0.5) {
        // baked mode: one map, one hardware-filtered (2x2 bilinear) compare tap
        // constant indices only (uniform loads a tiler preloads; a runtime index is a memory fetch per
        // pixel): the previous set of a sun step is picked with select()
        let noise = fract(52.9829189 * fract(dot(floor(frag), vec2f(0.06711056, 0.00583715))));
        let prev = noise < g.shadow_sets.z;
        let info = select(g.shadow_k[0], g.shadow_k[4], prev);
        let p = vec4f(world + n * info.x, 1.0);
        let st = vec2f(dot(select(g.shadow_u[0], g.shadow_u[4], prev), p), dot(select(g.shadow_v[0], g.shadow_v[4], prev), p));
        let z = dot(select(g.shadow_w[0], g.shadow_w[4], prev), p);
        let v = textureSampleCompareLevel(shadow_map, shadow_sampler, (st + 0.5) * g.shadow_params.x, i32(info.y), z);
        let inside = all(st >= vec2f(-0.5)) && all(st <= vec2f(g.shadow_params.y)) && z <= 0.9992;
        s = mix(select(1.0, v, inside), 1.0, fade);
    } else if (fade < 1.0) {
        let noise = fract(52.9829189 * fract(dot(floor(frag), vec2f(0.06711056, 0.00583715))));
        let bands = dot(clamp(vec4f(vz) * g.shadow_band_a + g.shadow_band_b, vec4f(0.0), vec4f(1.0)), vec4f(1.0));
        let kt = select(bands, floor(bands + noise), g.shadow_opts.x > 0.5);
        let kf = floor(kt);
        let t = kt - kf;
        // previous set while a sun step cross-fades
        let idx = u32(kf) + select(0u, 4u, noise < g.shadow_sets.z);
        let inv = g.shadow_params.x;
        let st_max = vec2f(g.shadow_params.y);
        {
            let info = g.shadow_k[idx];
            let p = vec4f(world + n * info.x, 1.0);
            let st = vec2f(dot(g.shadow_u[idx], p), dot(g.shadow_v[idx], p));
            let z = dot(g.shadow_w[idx], p);
            let f = fract(st);
            let base = st - f;
            let w = vec4f(2.0 - f, 1.0 + f);
            let r = vec4f(1.0) / w;
            let ua = (base - 0.5 + r.xy) * inv;
            let ub = (base + 2.5 - r.zw) * inv;
            let l = i32(info.y);
            let pcf = w.x * (w.y * textureSampleCompareLevel(shadow_map, shadow_sampler, ua, l, z)
                           + w.w * textureSampleCompareLevel(shadow_map, shadow_sampler, vec2f(ua.x, ub.y), l, z))
                    + w.z * (w.y * textureSampleCompareLevel(shadow_map, shadow_sampler, vec2f(ub.x, ua.y), l, z)
                           + w.w * textureSampleCompareLevel(shadow_map, shadow_sampler, ub, l, z));
            // outside the cascade's map or beyond its far plane: lit
            let inside = all(st >= vec2f(-0.5)) && all(st <= st_max) && z <= 0.9992;
            s = select(1.0, pcf * (1.0 / 9.0), inside);
        }
        if (t > 0.0) {
            // transition band: blend into the next cascade (a band only exists below the last one)
            let i2 = idx + 1u;
            let info = g.shadow_k[i2];
            let p = vec4f(world + n * info.x, 1.0);
            let st = vec2f(dot(g.shadow_u[i2], p), dot(g.shadow_v[i2], p));
            let z = dot(g.shadow_w[i2], p);
            let f = fract(st);
            let base = st - f;
            let w = vec4f(2.0 - f, 1.0 + f);
            let r = vec4f(1.0) / w;
            let ua = (base - 0.5 + r.xy) * inv;
            let ub = (base + 2.5 - r.zw) * inv;
            let l = i32(info.y);
            let pcf = w.x * (w.y * textureSampleCompareLevel(shadow_map, shadow_sampler, ua, l, z)
                           + w.w * textureSampleCompareLevel(shadow_map, shadow_sampler, vec2f(ua.x, ub.y), l, z))
                    + w.z * (w.y * textureSampleCompareLevel(shadow_map, shadow_sampler, vec2f(ub.x, ua.y), l, z)
                           + w.w * textureSampleCompareLevel(shadow_map, shadow_sampler, ub, l, z));
            let inside = all(st >= vec2f(-0.5)) && all(st <= st_max) && z <= 0.9992;
            s = mix(s, select(1.0, pcf * (1.0 / 9.0), inside), t);
        }
        s = mix(s, 1.0, fade);
    }
    return s;
}

// Clustered point + spot lights: only the lights assigned to this pixel's froxel.
fn cluster_lights(i_clip: vec4f, world: vec3f, n: vec3f, v: vec3f, albedo: vec3f, metallic: f32, rough: f32) -> vec3f {
    let vz = dot(g.view_z.xyz, world) + g.view_z.w;
    let cx = u32(clamp(i_clip.x * g.screen.z * f32(CLUSTER_X), 0.0, f32(CLUSTER_X - 1u)));
    let cy = u32(clamp(i_clip.y * g.screen.w * f32(CLUSTER_Y), 0.0, f32(CLUSTER_Y - 1u)));
    let cz = u32(clamp(floor(log(max(vz, g.cluster.x) / g.cluster.x) * g.cluster.z), 0.0, f32(CLUSTER_Z - 1u)));
    let cl = clusters[cx + cy * CLUSTER_X + cz * CLUSTER_X * CLUSTER_Y];
    var color = vec3f(0.0);
    // capped at MAX_LIGHTS (2048): a garbage count (draw-probe's patterned buffers read as u32 ~1e9) would hang the GPU
    let n_lights = min(cl.y, 2048u);
    for (var k = 0u; k < n_lights; k++) {
        let L = lights[light_indices[cl.x + k]];
        let to_l = L.pos_range.xyz - world;
        let dist = length(to_l);
        let range = L.pos_range.w;
        if (dist >= range) { continue; }
        let l = to_l / max(dist, 1e-4);
        var falloff = pow(clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0), 2.0) / (dist * dist + 1.0);
        if (L.dir_cos.w > -1.5) { // spot
            falloff *= smoothstep(L.dir_cos.w, L.extra.x, dot(-l, L.dir_cos.xyz));
        }
        color += brdf(n, v, l, albedo, metallic, rough) * L.color_intensity.rgb * L.color_intensity.a * falloff;
    }
    return color;
}

// Output is linear HDR into the scene target; the post pass tonemaps (alpha = "tonemap me" mask:
// 1 for scene colour, 0 for UI panels and debug views, which are shown as they are).
fn finish(c: vec3f, world: vec3f) -> vec3f {
    return sanitize(apply_fog(c, world));
}

// normalize() of a zero vector is NaN: edge-on triangles have zero screen-space derivatives, and a
// single NaN pixel showed up as a black dot with a bloom halo. Fall back instead.
fn safe_normal(v: vec3f, fallback: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if (l2 > 1e-20) { return v * inverseSqrt(l2); }
    let f2 = dot(fallback, fallback);
    return select(vec3f(0.0, 1.0, 0.0), fallback * inverseSqrt(max(f2, 1e-20)), f2 > 1e-20);
}

// Last line of defence for the HDR target: NaN / inf / absurd values (grazing-angle specular spikes)
// become finite. Comparisons with NaN are false, so NaN lanes take the 0 branch.
fn sanitize(c: vec3f) -> vec3f {
    let ok = (c >= vec3f(0.0)) & (c <= vec3f(6.0e4));
    return select(vec3f(0.0), min(c, vec3f(2.0e3)), ok);
}

// Derivatives of everything that needs them, taken once in uniform control flow.
struct Deriv {
    dpx: vec3f,
    dpy: vec3f,
    duvx: vec2f,
    duvy: vec2f,
}

fn derivs(i: VsOut) -> Deriv {
    return Deriv(dpdx(i.world), dpdy(i.world), dpdx(i.uv), dpdy(i.uv));
}

// Cotangent frame (Schüler): tangent/bitangent along +u/+v from screen-space derivatives.
fn cotangent_frame(n: vec3f, d: Deriv) -> mat3x3f {
    let dp2perp = cross(d.dpy, n);
    let dp1perp = cross(n, d.dpx);
    let t = dp2perp * d.duvx.x + dp1perp * d.duvy.x;
    let b = dp2perp * d.duvx.y + dp1perp * d.duvy.y;
    let invmax = inverseSqrt(max(max(dot(t, t), dot(b, b)), 1e-12));
    return mat3x3f(t * invmax, b * invmax, n);
}

// Parallax occlusion mapping: march the height field along the view ray in tangent space.
fn parallax_uv(uv: vec2f, view_ts: vec3f, scale: f32, d: Deriv) -> vec2f {
    let layers = mix(24.0, 8.0, clamp(abs(view_ts.z), 0.0, 1.0));
    let step = 1.0 / layers;
    let delta = (view_ts.xy / max(abs(view_ts.z), 0.15)) * scale * step;
    var cur_uv = uv;
    var cur_depth = 0.0;
    var map_depth = 1.0 - textureSampleGrad(height_tex, base_sampler, cur_uv, d.duvx, d.duvy).r;
    var prev_uv = uv;
    var prev_diff = 0.0;
    for (var k = 0; k < 32; k++) {
        if (cur_depth >= map_depth || f32(k) >= layers) { break; }
        prev_uv = cur_uv;
        prev_diff = map_depth - cur_depth;
        cur_uv -= delta;
        cur_depth += step;
        map_depth = 1.0 - textureSampleGrad(height_tex, base_sampler, cur_uv, d.duvx, d.duvy).r;
    }
    let after = map_depth - cur_depth;
    let w = after / min(after - prev_diff, -1e-4);
    return mix(cur_uv, prev_uv, clamp(w, 0.0, 1.0));
}

// Parallax depth after Material::parallax_fade: off beyond the fade distance and where one pixel
// covers so much of the texture (uv footprint) that the march would only shimmer.
fn parallax_scale(inst: Instance, world: vec3f, duvx: vec2f, duvy: vec2f) -> f32 {
    if (inst.tri.w <= 0.0) { return inst.maps.z; }
    let dist = length(g.camera_pos.xyz - world);
    let fw = max(length(duvx), length(duvy));
    return inst.maps.z * (1.0 - smoothstep(inst.tri.z, inst.tri.w, dist)) * (1.0 - smoothstep(0.008, 0.045, fw));
}

// Material::triplanar: base colour, normal map and parallax from world-space projections along x, y
// and z (no mesh UVs, no seams on round meshes), blended by |normal|^sharpness. Each axis has an
// explicit frame (u, v, projection axis; u x v = -axis like a face seen with u right, v down), the
// parallax ray is marched per axis in it with depth along the surface normal, the normal map tilts the
// surface normal along that axis' u / v.
struct TriSample {
    tex: vec4f,
    n: vec3f,
}

fn triplanar(i: VsOut, n: vec3f, v: vec3f, d: Deriv, inst: Instance) -> TriSample {
    let inv = 1.0 / inst.tri.x;
    var w = pow(abs(n), vec3f(max(inst.tri.y, 1.0)));
    w = w / max(w.x + w.y + w.z, 1e-6);
    let sg = select(vec3f(-1.0), vec3f(1.0), n >= vec3f(0.0));
    var tex = vec4f(0.0);
    var nsum = vec3f(0.0);
    var wsum = 0.0;
    for (var a = 0; a < 3; a++) {
        let wa = comp3(w, u32(a));
        if (wa < 0.03) { continue; }
        var U = vec3f(sg.y, 0.0, 0.0);
        var V = vec3f(0.0, 0.0, sg.y);
        if (a == 0) {
            U = vec3f(0.0, 0.0, -sg.x);
            V = vec3f(0.0, -1.0, 0.0);
        } else if (a == 2) {
            U = vec3f(sg.z, 0.0, 0.0);
            V = vec3f(0.0, -1.0, 0.0);
        }
        var uv = vec2f(dot(i.world, U), dot(i.world, V)) * inv;
        let dd = Deriv(d.dpx, d.dpy, vec2f(dot(d.dpx, U), dot(d.dpx, V)) * inv, vec2f(dot(d.dpy, U), dot(d.dpy, V)) * inv);
        let ps = parallax_scale(inst, i.world, dd.duvx, dd.duvy);
        if (ps > 0.0) {
            uv = parallax_uv(uv, vec3f(dot(v, U), dot(v, V), dot(v, n)), ps, dd);
        }
        tex += textureSampleGrad(base_tex, base_sampler, uv, dd.duvx, dd.duvy) * wa;
        if (inst.maps.x != 0.0) {
            let tn = textureSampleGrad(normal_tex, base_sampler, uv, dd.duvx, dd.duvy).xyz * 2.0 - 1.0;
            nsum += (U * tn.x + V * tn.y) * inst.maps.x * wa + n * tn.z * wa;
        }
        wsum += wa;
    }
    tex = tex / max(wsum, 1e-6);
    var r: TriSample;
    r.tex = tex;
    r.n = select(n, safe_normal(nsum, n), inst.maps.x != 0.0);
    return r;
}

// Terrain: 4 layers from a 2x2 atlas (base_tex), weights from the splat map (normal_tex slot),
// UVs from world XZ (instance: emissive_metallic = local corner xz + 1/size, maps = metres per tile).
fn terrain_albedo(i: VsOut, d: Deriv, inst: Instance) -> vec3f {
    let inv = inst.emissive_metallic.z;
    let suv = (i.world.xz - inst.emissive_metallic.xy) * inv;
    var w = textureSampleGrad(normal_tex, base_sampler, clamp(suv, vec2f(0.0), vec2f(1.0)), d.dpx.xz * inv, d.dpy.xz * inv);
    w = w / max(w.x + w.y + w.z + w.w, 1e-3);
    let pad = 1.0 / 16.0;
    let scale = 0.5 * (1.0 - 2.0 * pad);
    var c = vec3f(0.0);
    for (var k = 0; k < 4; k++) {
        let wk = comp4(w, u32(k));
        if (wk < 0.002) { continue; } // layer not present here: skip its (anisotropic) tap
        let tile = max(comp4(inst.maps, u32(k)), 0.01);
        let q = vec2f(f32(k % 2), f32(k / 2)) * 0.5 + vec2f(0.5 * pad);
        let uv = q + fract(i.world.xz / tile) * scale;
        c += textureSampleGrad(base_tex, base_sampler, uv, d.dpx.xz / tile * scale, d.dpy.xz / tile * scale).rgb * wk;
    }
    // large-scale variation against visible tiling
    return c * (0.82 + 0.36 * vnoise(i.world.xz * 0.035));
}

// Material::studs: analytic stud relief. A flat face shows a grid of standing LEGO studs (cylinder
// r_base, top bevel = cone to r_top over `bevel`, flat cap at `height`; stud units, centres at
// (i + 0.5) in uv * studs-per-uv). The view ray enters the stud slab at the top (shifted by
// view.xy / max(view.z, 0.16) in tangent space) and descends to the face; it is intersected with the
// 3x3 or 5x5 neighbouring studs analytically, the first hit wins. Result: tangent-space normal of the
// hit (cap = up, bevel = cone, wall = radial; plate = up), the uv of the hit point (the colour map
// follows the stud), a soft shade (0.92..1 by height on a stud, 0.95..1 within 0.16 of a stud's
// foot on the plate) and the weight (fades out where a stud is smaller than ~2 pixels).
struct StudHit {
    n: vec3f,
    uv: vec2f,
    shade: f32,
    w: f32,
}

fn stud_relief(uv: vec2f, view_ts: vec3f, st: vec4f, st2: vec4f, wide: bool, d: Deriv) -> StudHit {
    var r: StudHit;
    r.n = vec3f(0.0, 0.0, 1.0);
    r.uv = uv;
    r.shade = 1.0;
    let inv = st.x;
    let foot = max(length(d.duvx), length(d.duvy)) * inv; // studs per pixel
    r.w = 1.0 - smoothstep(0.3, 0.6, foot);
    if (r.w <= 0.0 || view_ts.z <= 0.0) { r.w = 0.0; return r; }
    let h = st.y;
    let rb = st.z;
    let rt = st.w;
    let bev = st2.x;
    let k = select(0.0, (rb - rt) / bev, bev > 1e-5);
    let s = uv * inv;
    let e = view_ts.xy / max(view_ts.z, 0.16);
    let o = s + e * h;  // ray entry at the top of the slab; p(t) = o - e t, height h - t
    let dq = -e;
    // only the cells whose stud can touch the ray's footprint (o -> s), at most 3x3 / 5x5 around its middle
    let mid = floor(s + e * (h * 0.5));
    let rad = select(1.0, 2.0, wide);
    let lo = max(ceil(min(o, s) - rb - 0.5), mid - rad);
    let hi = min(floor(max(o, s) + rb - 0.5), mid + rad);
    var best = 1e9;
    var bn = vec3f(0.0, 0.0, 1.0);
    for (var cy = lo.y; cy <= hi.y; cy += 1.0) {
        for (var cx = lo.x; cx <= hi.x; cx += 1.0) {
            let q0 = o - (vec2f(cx, cy) + 0.5);
            let c0 = dot(q0, q0);
            // cap (the ray starts at cap height)
            if (c0 <= rt * rt) {
                if (0.0 < best) { best = 0.0; bn = vec3f(0.0, 0.0, 1.0); }
                continue;
            }
            // bevel cone, t in [0, bev]: |q0 + t dq| = rt + k t
            if (bev > 1e-5) {
                let a = dot(dq, dq) - k * k;
                let b = 2.0 * (dot(q0, dq) - rt * k);
                let c = c0 - rt * rt;
                var t = -1.0;
                if (abs(a) < 1e-6) {
                    if (abs(b) > 1e-6) { t = -c / b; }
                } else {
                    let disc = b * b - 4.0 * a * c;
                    if (disc >= 0.0) {
                        let sq = sqrt(disc);
                        let t1 = (-b - sq) / (2.0 * a);
                        let t2 = (-b + sq) / (2.0 * a);
                        let lo = min(t1, t2);
                        let hi = max(t1, t2);
                        t = select(hi, lo, lo >= 0.0);
                    }
                }
                if (t >= 0.0 && t <= bev && t < best && rt + k * t >= 0.0) {
                    let q = q0 + dq * t;
                    best = t;
                    bn = normalize(vec3f(q / max(length(q), 1e-5), k));
                    continue;
                }
            }
            // wall, t in [bev, h]: |q0 + t dq| = rb
            let a = dot(dq, dq);
            if (a > 1e-8) {
                let b = 2.0 * dot(q0, dq);
                let c = c0 - rb * rb;
                let disc = b * b - 4.0 * a * c;
                if (disc >= 0.0) {
                    let t = (-b - sqrt(disc)) / (2.0 * a);
                    if (t >= bev && t <= h && t < best) {
                        let q = q0 + dq * t;
                        best = t;
                        bn = vec3f(q / max(length(q), 1e-5), 0.0);
                    }
                }
            }
        }
    }
    if (best <= h) {
        r.n = bn;
        r.uv = (o + dq * best) / inv;
        r.shade = mix(0.92, 1.0, (h - best) / max(h, 1e-5));
    } else {
        // plate: soft contact shade around the nearest stud's foot
        let dist = length(fract(s) - 0.5);
        r.shade = mix(0.95, 1.0, smoothstep(rb, rb + 0.16, dist));
    }
    r.shade = mix(1.0, r.shade, r.w);
    return r;
}

struct Surface {
    color: vec4f,  // linear HDR colour (fogged) + alpha
    n: vec3f,      // shading normal (for debug views)
    shadow: f32,
}

// --- Surface shader hook (`Renderer::add_surface_shader`, `Material::surface`) ---------------------
// A game's `fn surface(s: SurfaceIn) -> SurfaceOut` replaces the texture / normal-map / parallax / studs /
// triplanar block of `shade`; lighting, shadows, clustered lights, fog and tonemapping stay the engine's.
// The engine builds one module per surface shader with the block between the markers below replaced.
struct SurfaceIn {
    uv: vec2f,
    world: vec3f,      // world position
    n: vec3f,          // interpolated normal (back faces of double-sided materials mirrored)
    t: vec3f,          // tangent frame: +u direction
    b: vec3f,          //                +v direction
    v: vec3f,          // unit vector towards the camera
    dpx: vec3f,        // screen-space derivatives of world (x, y) and uv: textureSampleGrad(.., uv, duvx, duvy)
    dpy: vec3f,
    duvx: vec2f,
    duvy: vec2f,
    color: vec4f,      // linear vertex colour (white = none)
    base_color: vec4f, // Material::base_color (alpha includes MeshRenderer::opacity)
    params0: vec4f,    // Material::surface_params[0]
    params1: vec4f,    // Material::surface_params[1]
    front: bool,
    dist: f32,         // distance to the camera
    time: f32,         // seconds (simulation clock)
    roughness: f32,    // the material's values (SurfaceOut starts with them in surface_defaults)
    metallic: f32,
    emissive: vec3f,
    clearcoat: f32,
    clearcoat_roughness: f32,
    subsurface: f32,
}

struct SurfaceOut {
    albedo: vec3f,
    alpha: f32,            // alpha test (AlphaMode::Mask) and blending use it
    normal: vec3f,         // shading normal (world space) of the base lobe
    coat_normal: vec3f,    // normal of the clear-coat lobe and its ambient specular
    roughness: f32,
    metallic: f32,
    emissive: vec3f,
    clearcoat: f32,
    clearcoat_roughness: f32,
    subsurface: f32,
}

// The material as the built-in shading would see it without maps: base texture x base colour x vertex
// colour, the interpolated normal, the material's roughness / metallic / emissive / coat / subsurface.
fn surface_defaults(s: SurfaceIn) -> SurfaceOut {
    let tex = textureSampleGrad(base_tex, base_sampler, s.uv, s.duvx, s.duvy);
    return SurfaceOut(tex.rgb * s.base_color.rgb * s.color.rgb, tex.a * s.base_color.a * s.color.a, s.n, s.n,
        s.roughness, s.metallic, s.emissive, s.clearcoat, s.clearcoat_roughness, s.subsurface);
}

// SURFACE_HOOK_BEGIN
const SURFACE_HOOK: bool = false;
fn surface(s: SurfaceIn) -> SurfaceOut { return surface_defaults(s); }
// SURFACE_HOOK_END

fn shade(i: VsOut, front: bool, d: Deriv, face_n: vec3f) -> Surface {
    let inst = instances[i.inst];
    // Double-sided back faces: mirror the shading normal at the triangle plane (equals flipping for
    // a flat pane; keeps the up tilt of foliage normals, which flipping turned black).
    let nn = safe_normal(i.normal, vec3f(0.0, 1.0, 0.0));
    var n = select(nn, normalize(nn - 2.0 * dot(nn, face_n) * face_n), !front);
    let n_geo = n; // before normal mapping (horizon occlusion of the ambient specular)
    let v = normalize(g.camera_pos.xyz - i.world);
    // cotangent_frame assumes a y-up screen; WebGPU's y-down flips T and B (front faces). Orient the
    // frame by the uv gradient so T / B are the true +u / +v directions everywhere (normal maps, parallax
    // and studs: height white = high, normal map x along +u, y along +v, as texgen bakes them).
    // Only built when something reads it (normal map, parallax, studs, triplanar, surface shader): the
    // derivative frame is ~40 ALU per pixel, a cost PowerVR felt on every plain material.
    let skip = u32(g.ldr.w);
    let is_terrain = inst.params.z < -0.5;
    let need_tbn = SURFACE_HOOK || (!is_terrain && (inst.maps.x != 0.0
        || (!LEAN && (inst.maps.z > 0.0 || inst.studs.x > 0.0 || inst.tri.x > 0.0))));
    var tbn = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), n);
    if (need_tbn && (skip & 1u) == 0u) {
        let tbn0 = cotangent_frame(n, d);
        let ori = dot(d.dpx, tbn0[0]) * d.duvx.x + dot(d.dpy, tbn0[0]) * d.duvy.x;
        let fs = select(-1.0, 1.0, ori >= 0.0);
        tbn = mat3x3f(tbn0[0] * fs, tbn0[1] * fs, tbn0[2]);
    }

    // material values (a surface shader may replace them)
    var metallic = select(inst.emissive_metallic.a, 0.0, is_terrain);
    var rough = clamp(inst.params.x, 0.04, 1.0);
    var coat = select(0.0, inst.normal[0].w, !is_terrain);   // Material::clearcoat
    var coat_rough = inst.normal[1].w;
    var sss = select(0.0, inst.normal[3].w, !is_terrain);    // Material::subsurface
    var emissive = inst.emissive_metallic.rgb;
    var albedo: vec3f;
    var alpha: f32;
    var tex_a = 1.0; // base texture alpha (UI cut-out)
    var coat_n = n;
    if (SURFACE_HOOK) {
        let so = surface(SurfaceIn(i.uv, i.world, n, tbn[0], tbn[1], v, d.dpx, d.dpy, d.duvx, d.duvy, i.color,
            inst.base_color, inst.studs, inst.studs2, front, length(g.camera_pos.xyz - i.world), g.time.x,
            rough, metallic, emissive, coat, coat_rough, sss));
        n = safe_normal(so.normal, n);
        coat_n = safe_normal(so.coat_normal, n);
        albedo = so.albedo;
        alpha = so.alpha;
        rough = clamp(so.roughness, 0.04, 1.0);
        metallic = clamp(so.metallic, 0.0, 1.0);
        emissive = so.emissive;
        coat = clamp(so.clearcoat, 0.0, 1.0);
        coat_rough = clamp(so.clearcoat_roughness, 0.02, 1.0);
        sss = clamp(so.subsurface, 0.0, 1.0);
    } else {
        var uv = i.uv;
        let tri_on = !LEAN && inst.tri.x > 0.0 && !is_terrain;
        var ps = 0.0;
        if (!LEAN) { ps = parallax_scale(inst, i.world, d.duvx, d.duvy); }
        if (!LEAN && ps > 0.0 && !is_terrain && !tri_on) { // parallax occlusion mapping
            let view_ts = vec3f(dot(v, tbn[0]), dot(v, tbn[1]), dot(v, tbn[2]));
            uv = parallax_uv(uv, view_ts, ps, d);
        }
        // Material::studs (render.stud_relief = quality, 0 = off)
        var stud = StudHit(vec3f(0.0, 0.0, 1.0), uv, 1.0, 0.0);
        let stud_tbn = tbn;
        if (!LEAN && inst.studs.x > 0.0 && g.shadow_sets.w > 0.5 && !is_terrain && !tri_on && (inst.studs2.z < 0.5 || n_geo.y > 0.5)) {
            let view_ts = vec3f(dot(v, stud_tbn[0]), dot(v, stud_tbn[1]), dot(v, stud_tbn[2]));
            stud = stud_relief(uv, view_ts, inst.studs, inst.studs2, g.shadow_sets.w > 1.5, d);
            uv = mix(uv, stud.uv, step(0.5, stud.w)); // the colour map follows the stud (no half shift)
        }
        var tex = textureSampleGrad(base_tex, base_sampler, uv, d.duvx, d.duvy);
        if (is_terrain) {
            tex = vec4f(terrain_albedo(i, d, inst), 1.0);
        }
        if (tri_on) {
            let t = triplanar(i, n, v, d, inst);
            tex = t.tex;
            n = t.n;
        } else if (inst.maps.x != 0.0 && !is_terrain && (skip & 1u) == 0u) { // tangent-space normal map
            var tn = textureSampleGrad(normal_tex, base_sampler, uv, d.duvx, d.duvy).xyz * 2.0 - 1.0;
            tn = vec3f(tn.xy * inst.maps.x, tn.z);
            n = normalize(tbn * tn);
        }
        if (stud.w > 0.0) { // the stud normal replaces the surface (and normal-map) normal
            n = normalize(mix(n, normalize(stud_tbn * stud.n), stud.w * inst.studs2.y));
        }
        coat_n = n;
        tex_a = tex.a;
        alpha = inst.base_color.a * tex.a * i.color.a;
        albedo = tex.rgb * inst.base_color.rgb * i.color.rgb * stud.shade;
    }

    let alpha_mode = inst.params.w;
    if (alpha_mode > 0.0) {            // mask (alpha test)
        if (ALPHA_TEST && alpha < alpha_mode) { discard; }
        alpha = 1.0;
    } else if (alpha_mode == 0.0) {    // opaque
        alpha = 1.0;
    }
    let checker = inst.params.y;
    if (checker > 0.0) {
        let c = floor(i.world.x * checker) + floor(i.world.z * checker);
        albedo *= select(1.0, 0.78, (i32(c) & 1) == 0);
    }
    // The sun term is brdf * n_l * shadow: surfaces facing away from the sun (n_l = 0) and unlit / UI
    // surfaces never use the shadow term, so they skip the shadow-map taps (debug view 2 shows it).
    let l_sun = normalize(-g.sun_dir.xyz);
    var shadow = 1.0;
    if (g.shadow_opts.w > 0.5 && (skip & 8u) == 0u && ((dot(n, l_sun) > -0.5 * sss && inst.params.z < 0.5) || g.counts.z == 2u)) {
        shadow = shadow_factor(i.world, n, i.clip.xy);
    }

    if (inst.params.z > 1.5) { // ui surface (world panels): texture as-is, alpha-tested
        if (ALPHA_TEST && tex_a < 0.5) { discard; }
        return Surface(vec4f(albedo, 0.0), n, shadow); // alpha 0: not tonemapped
    }
    // one call of finish (fog) for lit and unlit (see shadow_factor: one call site per sampling helper)
    var color = albedo + emissive; // unlit
    if (inst.params.z <= 0.5) {
        let sun = g.sun_color.rgb * g.sun_dir.w;
        if (!LEAN && (sss > 0.0 || coat > 0.0)) {
            color = brdf_plastic(n, coat_n, v, l_sun, albedo, metallic, rough, sss, coat, coat_rough) * sun * shadow;
            if (sss > 0.0) { // thin back-light translucency (unshadowed: back faces would self-shadow)
                let sc = select(inst.normal[3].rgb, albedo, inst.normal[3].r < 0.0);
                let back = pow(clamp(dot(v, -normalize(l_sun + n * 0.3)), 0.0, 1.0), 4.0) * sss * 0.25;
                color += back * sc * sun;
            }
        } else if ((skip & 4u) != 0u) {
            color = albedo * (1.0 / PI) * max(dot(n, l_sun), 0.0) * sun * shadow;
        } else {
            color = brdf(n, v, l_sun, albedo, metallic, rough) * sun * shadow;
        }
        // no visible light: skip the froxel lookup (a log, a dependent storage read) entirely
        if (g.counts.x > 0u && (skip & 2u) == 0u) {
            color += cluster_lights(i.clip, i.world, n, v, albedo, metallic, rough);
        }
        if ((skip & 32u) == 0u) {
            let hemi = mix(g.ground_color.rgb, g.sky_color.rgb, n.y * 0.5 + 0.5);
            color += hemi * albedo * (1.0 - metallic * 0.6);
        }
        if (g.push.w > 0.0) {
            color += ambient_specular(n, n_geo, v, albedo, metallic, rough) * g.push.w;
            if (coat > 0.0) { color += ambient_specular(coat_n, n_geo, v, vec3f(0.04), 0.0, coat_rough) * g.push.w * coat; }
        }
        if (!is_terrain) { color += emissive; }
    }
    var out = sanitize(color);
    if ((skip & 16u) == 0u) { out = finish(color, i.world); }
    return Surface(vec4f(out, alpha), n, shadow);
}

// render.ambient_specular: the hemisphere (ground -> sky colour) seen in the reflection direction,
// weighted by Karis' analytic split-sum environment BRDF (F0 0.04 for dielectrics, albedo for
// metals): a fresnel rim and sky sheen outside the sun's highlight that fades with roughness.
// Reflections that point below the geometric surface are occluded.
fn ambient_specular(n: vec3f, n_geo: vec3f, v: vec3f, albedo: vec3f, metallic: f32, rough: f32) -> vec3f {
    let r = reflect(-v, n);
    let env = mix(g.ground_color.rgb, g.sky_color.rgb, smoothstep(-0.3, 0.3, r.y));
    let nv = max(dot(n, v), 1e-4);
    let c = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
    let a004 = min(c.x * c.x, exp2(-9.28 * nv)) * c.x + c.y;
    let ab = vec2f(-1.04, 1.04) * a004 + c.zw;
    let f0 = mix(vec3f(0.04), albedo, metallic);
    let horizon = clamp(1.0 + 1.5 * dot(r, n_geo), 0.0, 1.0);
    return env * (f0 * ab.x + ab.y) * horizon * horizon;
}

fn debug_out(s: Surface) -> vec4f {
    if (g.counts.z == 1u) { return vec4f(pow(s.n * 0.5 + 0.5, vec3f(2.2)), 0.0); }  // normals (incl. normal maps)
    if (g.counts.z == 2u) { return vec4f(vec3f(s.shadow), 0.0); }   // shadow term
    return s.color;
}

// debug_view 3: shadow cascade (red, green, blue, yellow; grey = beyond), 4: lights per cluster
fn debug_extra(i: VsOut) -> vec4f {
    if (g.counts.z == 3u) {
        let vz = dot(g.view_z.xyz, i.world) + g.view_z.w;
        var k = 0u;
        loop {
            if (k >= g.counts.w || vz <= comp4(g.cascade_splits, k)) { break; }
            k++;
        }
        var col = vec3f(0.35);
        col = select(col, vec3f(1.0, 0.9, 0.2), k == 3u);
        col = select(col, vec3f(0.3, 0.45, 1.0), k == 2u);
        col = select(col, vec3f(0.25, 1.0, 0.3), k == 1u);
        col = select(col, vec3f(1.0, 0.25, 0.2), k == 0u);
        return vec4f(col * 0.6, 0.0);
    }
    let vz = dot(g.view_z.xyz, i.world) + g.view_z.w;
    let cx = u32(clamp(i.clip.x * g.screen.z * f32(CLUSTER_X), 0.0, f32(CLUSTER_X - 1u)));
    let cy = u32(clamp(i.clip.y * g.screen.w * f32(CLUSTER_Y), 0.0, f32(CLUSTER_Y - 1u)));
    let cz = u32(clamp(floor(log(max(vz, g.cluster.x) / g.cluster.x) * g.cluster.z), 0.0, f32(CLUSTER_Z - 1u)));
    let n = f32(clusters[cx + cy * CLUSTER_X + cz * CLUSTER_X * CLUSTER_Y].y);
    let t = clamp(n / 32.0, 0.0, 1.0);
    return vec4f(mix(vec3f(0.02, 0.02, 0.1), vec3f(1.0, 0.85, 0.1), sqrt(t)) * select(1.0, 0.0, n == 0.0) + vec3f(0.03), 0.0);
}

// Opaque + alpha-tested geometry.
// Depth prepass (render.depth_prepass): same vertex shader, no colour written.
@fragment
fn fs_depth() -> @location(0) vec4f {
    return vec4f(0.0);
}

@fragment
fn fs_main(i: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    // One exit, no early return / discard ahead of the derivatives: since an early-return debug_view 5
    // block with its own discard sat here (eb149bb .. b9d2af5) a PowerVR B-series phone (Android 10,
    // Chrome 158) rendered nothing at all (white canvas, gpu_visible 0, no GPU timestamps, no errors).
    let d = derivs(i);
    var c: vec4f;
    if (g.counts.z == 5u) {
        // debug_view 5: base texture x colour only, no lighting (what shading costs: compare
        // gpu_ms.opaque); no alpha test (mask materials show their whole quads)
        let inst = instances[i.inst];
        let tex = textureSampleGrad(base_tex, base_sampler, i.uv, d.duvx, d.duvy);
        c = vec4f(tex.rgb * inst.base_color.rgb * i.color.rgb, 1.0);
    } else {
        let face_n = safe_normal(cross(d.dpx, d.dpy), i.normal);
        let s = shade(i, front, d, face_n);
        c = debug_out(s);
        if (g.counts.z >= 3u) { c = debug_extra(i); }
    }
    return ldr_opaque(c, i.clip.xy);
}

// --- Blend pass: the opaque depth buffer is readable here -------------------------------------
@group(0) @binding(5) var scene_depth: texture_depth_multisampled_2d;
// Resolved opaque scene colour (water refraction + screen-space reflections).
@group(0) @binding(9) var scene_color: texture_2d<f32>;

fn linear_depth(z: f32) -> f32 {
    let n = g.time.y;
    let f = g.time.z;
    return n * f / (f - z * (f - n));
}

fn hash2(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453);
}

fn vnoise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2f(1.0, 0.0)), u.x), mix(hash2(i + vec2f(0.0, 1.0)), hash2(i + vec2f(1.0, 1.0)), u.x), u.y);
}

// Forward differences of vnoise over a step `e` in x and in y, i.e. (vnoise(p + (e, 0)) - vnoise(p)) / e
// and the same for y, from the four corner hashes of the cell of p (one noise lookup instead of
// three; the smoothstep weights have zero slope at the cell borders, so clamping the step at a
// border changes nothing visible).
fn vnoise_grad(p: vec2f, e: f32) -> vec2f {
    let i = floor(p);
    let f = fract(p);
    let a = hash2(i);
    let b = hash2(i + vec2f(1.0, 0.0));
    let c = hash2(i + vec2f(0.0, 1.0));
    let d = hash2(i + vec2f(1.0, 1.0));
    let u = f * f * (3.0 - 2.0 * f);
    let fe = min(f + e, vec2f(1.0));
    let ue = fe * fe * (3.0 - 2.0 * fe);
    let h0 = mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
    let hx = mix(mix(a, b, ue.x), mix(c, d, ue.x), u.y);
    let hy = mix(mix(a, b, u.x), mix(c, d, u.x), ue.y);
    return vec2f(hx - h0, hy - h0) / e;
}

// Screen-space reflection: march the reflected ray through the opaque depth buffer (geometric
// steps, then bisection). Returns (colour, confidence); confidence fades at the screen border and
// with distance, the caller falls back to the sky.
fn ssr(origin: vec3f, r: vec3f) -> vec4f {
    // Only the part of the ray inside the bounds of the opaque scene can hit anything: rays that
    // miss them (open sea reflecting the sky) cost nothing, the others skip the steps outside.
    let rs = select(r, vec3f(1e-6), abs(r) < vec3f(1e-6));
    let ta = (g.scene_min.xyz - origin) / rs;
    let tb = (g.scene_max.xyz - origin) / rs;
    let t_lo = min(ta, tb);
    let t_hi = max(ta, tb);
    let t_in = max(max(t_lo.x, t_lo.y), t_lo.z);
    let t_out = min(min(t_hi.x, t_hi.y), t_hi.z);
    if (t_out < max(t_in, 0.0)) { return vec4f(0.0); }
    // the clip position is linear in t: two matrix products for the whole march
    let c0 = g.view_proj * vec4f(origin, 1.0);
    let cd = g.view_proj * vec4f(r, 0.0);
    var t = 0.35;
    var prev = 0.0;
    let max_t = 400.0;
    for (var s = 0; s < 22; s++) {
        if (prev > t_out) { break; } // left the scene bounds
        if (t < t_in) { // not there yet: same step sequence, no depth lookups
            prev = t;
            t = t * 1.3 + 0.25;
            if (t > max_t) { break; }
            continue;
        }
        let c = c0 + cd * t;
        if (c.w <= g.time.y) { break; }
        let uv = vec2f(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
        if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { break; }
        let sd = linear_depth(textureLoad(scene_depth, vec2i(uv * g.screen.xy), 0));
        if (c.w > sd) {
            if (c.w - sd > max(t * 0.06, 0.25) + (t - prev)) { break; } // passed behind: no hit
            var lo = prev;
            var hi = t;
            var huv = uv;
            for (var b = 0; b < 5; b++) {
                let mid = 0.5 * (lo + hi);
                let cm = c0 + cd * mid;
                let um = vec2f(cm.x / cm.w * 0.5 + 0.5, 0.5 - cm.y / cm.w * 0.5);
                let dm = linear_depth(textureLoad(scene_depth, vec2i(clamp(um, vec2f(0.0), vec2f(0.9999)) * g.screen.xy), 0));
                if (cm.w > dm) { hi = mid; huv = um; } else { lo = mid; }
            }
            huv = clamp(huv, vec2f(0.0), vec2f(0.9999));
            let col = textureLoad(scene_color, vec2i(huv * g.screen.xy), 0).rgb;
            let edge = smoothstep(0.0, 0.1, min(min(huv.x, 1.0 - huv.x), min(huv.y, 1.0 - huv.y)));
            let far = 1.0 - smoothstep(max_t * 0.5, max_t, t);
            return vec4f(col, edge * far);
        }
        prev = t;
        t = t * 1.3 + 0.25;
        if (t > max_t) { break; }
    }
    return vec4f(0.0);
}

// Light patterns on the ground below water: two layers of warped noise ridges.
fn caustics(p: vec2f, t: f32) -> f32 {
    var c = 0.0;
    for (var k = 0; k < 2; k++) {
        let s = 1.1 + f32(k) * 0.8;
        let q = p * s + vec2f(t * 0.21, -t * 0.17) * (1.0 + f32(k) * 0.6);
        let w = vnoise(q * 0.6 + vec2f(t * 0.05, 0.0)) * 1.4;
        let n = vnoise(q + vec2f(w, -w));
        c += pow(1.0 - abs(n * 2.0 - 1.0), 7.0);
    }
    return c;
}

// Water (params.z == 3): Gerstner waves + three octaves of drifting ripples; refraction of the
// opaque scene with per-channel absorption (red fades first) and in-scattering towards the deep
// colour; caustics on the ground below; reflections = screen-space reflections over the full sky
// (atmosphere, clouds, moon, skybox); GGX sun specular + glint; subsurface glow through crests;
// shore and crest foam; soft shore edge.
// Material: base_color = deep colour, emissive = shallow colour, emissive.a = foam,
// params.y = clarity (m), maps = (vertex spacing, wave height, chop, wave scale).
fn water(i: VsOut, d: Deriv) -> vec4f {
    let inst = instances[i.inst];
    let t = g.time.x;
    let fp = max(length(d.dpx), length(d.dpy));
    let base = i.uv; // undisplaced world xz (set by vs_main)
    let wv = gerstner(base, t, inst.maps.y, inst.maps.w, inst.maps.z, fp);
    var r = vec2f(0.0);
    for (var k = 0; k < 3; k++) {
        // scales 3.1, 7.3, 15.7 and a drift per octave, picked with select (no runtime array index)
        let f = select(select(15.7, 7.3, k == 1), 3.1, k == 0) * inst.maps.w;
        let dr = select(select(vec2f(0.15, -0.45), vec2f(-0.25, 0.4), k == 1), vec2f(0.35, 0.2), k == 0);
        let q = base * f + dr * t * sqrt(f) * 0.9;
        let gr = vnoise_grad(q, 0.05);
        let gx = gr.x;
        let gz = gr.y;
        let fade = 1.0 - smoothstep(0.5, 2.0, f * fp * 6.28);
        r += vec2f(gx, gz) * f * 0.03 * fade * (inst.maps.y / max(inst.maps.y, 0.02) * 0.6 + 0.4);
    }
    let n = normalize(normalize(wv.n) + vec3f(-r.x, 0.0, -r.y));
    let v = normalize(g.camera_pos.xyz - i.world);
    let n_v = clamp(dot(n, v), 0.0, 1.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - n_v, 5.0);
    let l_sun = normalize(-g.sun_dir.xyz);
    var shadow = 1.0;
    if (g.shadow_opts.w > 0.5) { shadow = shadow_factor(i.world, vec3f(0.0, 1.0, 0.0), i.clip.xy); }

    // --- refraction: offset the scene lookup along the wave normal, unless that lands in front
    let px = vec2i(i.clip.xy);
    let water_lin = linear_depth(i.clip.z);
    let max_px = vec2i(g.screen.xy) - vec2i(1);
    let off = n.xz * g.misc.y * g.screen.y * 0.035 / (1.0 + water_lin * 0.06);
    var q = clamp(vec2i(i.clip.xy + off), vec2i(0), max_px);
    var raw = textureLoad(scene_depth, q, 0);
    if (linear_depth(raw) < water_lin) {
        q = px;
        raw = textureLoad(scene_depth, px, 0);
    }
    let scene_lin = linear_depth(raw);
    let thickness = max(scene_lin - water_lin, 0.0); // view-depth difference below the surface
    var refracted = textureLoad(scene_color, q, 0).rgb;

    // caustics on the ground below (reconstructed from the depth buffer)
    if (g.misc.z > 0.0 && raw < 1.0) {
        let uvq = (vec2f(q) + 0.5) * g.screen.zw;
        let wp = g.inv_view_proj * vec4f(uvq.x * 2.0 - 1.0, 1.0 - uvq.y * 2.0, raw, 1.0);
        let bottom = wp.xyz / wp.w;
        let below = i.world.y - bottom.y;
        let k = caustics(bottom.xz * inst.maps.w * 1.5, t) * g.misc.z * exp(-below * 0.5) * smoothstep(0.02, 0.3, below);
        refracted *= 1.0 + k * clamp(g.sun_dir.w * 0.25, 0.0, 1.5) * shadow;
    }

    // --- absorption + in-scattering (Beer-Lambert, red absorbed first)
    let clarity = max(inst.params.y, 0.05);
    let absorb = exp(-thickness / clarity * vec3f(2.2, 0.9, 0.65));
    let depth_t = 1.0 - exp(-thickness / clarity);
    let deep = inst.base_color.rgb;
    let shallow = inst.emissive_metallic.rgb;
    let lit = g.sun_color.rgb * g.sun_dir.w * (0.2 + 0.3 * max(dot(n, l_sun), 0.0)) * shadow + g.sky_color.rgb * 0.7;
    let scatter = mix(shallow, deep, depth_t) * lit;
    var body = refracted * absorb + scatter * (1.0 - absorb.g);
    // subsurface glow: sunlight through the thin crests towards the viewer
    let hs = normalize(l_sun + n * 0.6);
    let sss = pow(clamp(dot(v, -hs), 0.0, 1.0), 4.0) * clamp(wv.crest * 0.6 + 0.4, 0.0, 1.0);
    body += shallow * g.sun_color.rgb * g.sun_dir.w * sss * 0.8 * shadow;

    // --- reflection: SSR over the full sky
    var rd = reflect(-v, n);
    rd = normalize(vec3f(rd.x, max(rd.y, 0.015), rd.z));
    var reflection = sky_full(rd, false);
    if (g.misc.x > 0.5 && fresnel > 0.04) { // below that a reflection is barely visible
        let hit = ssr(i.world + n * 0.02, rd);
        reflection = mix(reflection, hit.rgb, hit.a);
    }

    // --- sun specular (GGX, smooth) + glint
    let h = normalize(l_sun + v);
    let n_l = max(dot(n, l_sun), 0.0);
    let rough = clamp(inst.params.x, 0.02, 0.5) + fp * 0.02;
    let spec = d_ggx(max(dot(n, h), 0.0), rough * rough) * v_smith(max(n_v, 1e-3), n_l, rough * rough) * f_schlick(vec3f(0.02), max(dot(v, h), 0.0)) * n_l;
    let glint = pow(max(dot(n, h), 0.0), 900.0) * 4.0;
    let sun_spec = g.sun_color.rgb * g.sun_dir.w * shadow * (spec + glint);

    // --- foam: shore (thin water) and crests
    let foam_amt = inst.emissive_metallic.a;
    let fn1 = vnoise(base * 5.5 + vec2f(t * 0.4, -t * 0.3));
    let fn2 = vnoise(base * 13.0 - vec2f(t * 0.2, t * 0.5));
    let shore = smoothstep(0.35, 0.0, thickness) * smoothstep(0.35, 0.75, fn1 * 0.7 + fn2 * 0.3 + 0.25);
    let crest = smoothstep(0.55, 0.95, wv.crest + (fn2 - 0.5) * 0.35) * smoothstep(0.3, 0.7, fn1) * clamp(inst.maps.z, 0.0, 1.0);
    let foam = clamp((shore + crest) * foam_amt, 0.0, 1.0);

    var color = mix(body, reflection, fresnel) + sun_spec;
    color = mix(color, vec3f(0.92, 0.95, 0.97) * (lit * 0.9 + 0.05), foam);
    let edge = smoothstep(0.0, 0.08, thickness); // soft intersection with the shore
    let alpha = clamp(edge, 0.0, 1.0) * inst.base_color.a;
    if (g.counts.z == 1u) { return vec4f(pow(n * 0.5 + 0.5, vec3f(2.2)), 0.0); }
    return vec4f(finish(color, i.world), alpha);
}

@fragment
fn fs_blend(i: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let d = derivs(i);
    let face_n = safe_normal(cross(d.dpx, d.dpy), i.normal);
    if (instances[i.inst].params.z > 2.5) {
        return ldr_blended(water(i, d), i.clip.xy);
    }
    return ldr_blended(debug_out(shade(i, front, d, face_n)), i.clip.xy);
}

// --- GPU grass (see vegetation.rs) -------------------------------------------------------------
struct GrassParams {
    terrain: vec4f,     // local corner x, z, size, res
    center: vec4f,      // local camera x, z, radius, spacing
    blade: vec4f,       // height, width, full-density fraction, time
    wind: vec4f,        // dir x, z, strength, grid side
    color_base: vec4f,
    color_tip: vec4f,
    layer: vec4u,       // x = splat channel, y = grid side
}
@group(2) @binding(0) var<uniform> grass: GrassParams;
@group(2) @binding(1) var height_map: texture_2d<f32>;
@group(2) @binding(2) var splat_map: texture_2d<f32>;

fn hash1(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(12.9898, 78.233))) * 43758.5453);
}

fn terrain_h(local_xz: vec2f) -> f32 {
    let res = i32(grass.terrain.w);
    let g = clamp((local_xz - grass.terrain.xy) / grass.terrain.z * f32(res - 1), vec2f(0.0), vec2f(f32(res - 1)));
    let i0 = vec2i(floor(g));
    let f = g - vec2f(i0);
    let i1 = min(i0 + 1, vec2i(res - 1));
    let h00 = textureLoad(height_map, i0, 0).r;
    let h10 = textureLoad(height_map, vec2i(i1.x, i0.y), 0).r;
    let h01 = textureLoad(height_map, vec2i(i0.x, i1.y), 0).r;
    let h11 = textureLoad(height_map, i1, 0).r;
    return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

@vertex
fn vs_grass(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    var o: VsOut;
    o.inst = 0u;
    o.color = vec4f(1.0);
    o.clip = vec4f(2.0, 2.0, 2.0, 1.0); // culled unless placed below
    let n = grass.layer.y;
    let sp = grass.center.w;
    let ix = i32(ii % n) - i32(n / 2u);
    let iz = i32(ii / n) - i32(n / 2u);
    let cell = floor(grass.center.xy / sp) + vec2f(f32(ix), f32(iz));
    let r1 = hash1(cell);
    let r2 = hash1(cell + 17.31);
    let r3 = hash1(cell * 1.7 + 3.1);
    let p = (cell + vec2f(r1, r2)) * sp;
    let d = distance(p, grass.center.xy);
    let radius = grass.center.z;
    if (d > radius) { return o; }
    // terrain bounds + density (splat weight) + distance thinning
    let suv = (p - grass.terrain.xy) / grass.terrain.z;
    if (any(suv < vec2f(0.0)) || any(suv > vec2f(1.0))) { return o; }
    let res = i32(grass.terrain.w);
    let st = textureLoad(splat_map, vec2i(suv * f32(res - 1) + 0.5), 0);
    let total = max(st.x + st.y + st.z + st.w, 1e-3);
    let w = comp4(st, grass.layer.x) / total;
    let full = radius * grass.blade.z;
    let keep = select(1.0, mix(1.0, 0.12, clamp((d - full) / max(radius - full, 1e-3), 0.0, 1.0)), d > full);
    if (r3 > w * keep) { return o; }
    // blade: 5 triangles, 3 segments tapering to a tip
    // 15 vertices: (side, level) per vertex — two quads (4 tris) and a tip triangle
    // vertices 0..11 = two quads (q6 = vi % 6: sides -1 1 -1 1 1 -1, level offset 0 0 1 0 1 1),
    // 12..14 = the tip (sides -1 1 0, levels 2 2 3); bit maths + select, no runtime array index
    let q6 = vi % 6u;
    let tip = vi - 12u;
    let side = select(select(-1.0, 1.0, q6 == 1u || q6 == 3u || q6 == 4u), select(select(-1.0, 1.0, tip == 1u), 0.0, tip == 2u), vi >= 12u);
    let lvl = select(vi / 6u + select(0u, 1u, q6 == 2u || q6 >= 4u), select(2u, 3u, tip == 2u), vi >= 12u);
    // level heights 0, 0.4, 0.75, 1 and widths 1, 0.8, 0.45, 0
    let t = select(select(select(1.0, 0.75, lvl == 2u), 0.4, lvl == 1u), 0.0, lvl == 0u);
    let wl = select(select(select(0.0, 0.45, lvl == 2u), 0.8, lvl == 1u), 1.0, lvl == 0u);
    let thin = 1.0 / sqrt(max(keep, 0.12));
    let h = grass.blade.x * (0.6 + 0.8 * r1) * mix(1.0, 0.85, 1.0 - keep);
    let width = grass.blade.y * wl * min(thin, 2.5);
    let yaw = r2 * 6.2831;
    let across = vec3f(cos(yaw), 0.0, sin(yaw));
    let facing = vec3f(-sin(yaw), 0.0, cos(yaw));
    // wind + natural lean, growing with height²
    let time = grass.blade.w;
    let gust = sin(time * 1.7 + dot(p, vec2f(0.21, 0.17)) + r1 * 2.0) * 0.6 + sin(time * 3.1 + p.x * 0.5) * 0.25;
    var bend = (grass.wind.xy * grass.wind.z * (0.5 + gust) + (vec2f(r1, r2) - 0.5) * 0.35) * t * t * h;
    let base = vec3f(p.x, terrain_h(p), p.y);
    if (g.push.x > 0.0) { // pushers flatten blades around them
        let pb = push_offset(base, h, 1.6).xz;
        let lim = 0.85 * h;
        bend = (bend + pb * t * t);
        let bl = length(bend);
        if (bl > lim) { bend = bend / bl * lim; }
    }
    let world = base + across * side * width * 0.5 + vec3f(bend.x, h * t * (1.0 - 0.15 * length(bend) / max(h, 1e-3)), bend.y);
    o.clip = g.view_proj * vec4f(world, 1.0);
    o.world = world;
    o.normal = normalize(mix(facing + vec3f(bend.x, 0.0, bend.y), vec3f(0.0, 1.0, 0.0), 0.55));
    o.uv = vec2f(r3, t);
    return o;
}

@fragment
fn fs_grass(i: VsOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let n = normalize(select(-i.normal, i.normal, front) * vec3f(1.0, 0.0, 1.0) * 0.4 + vec3f(0.0, 1.0, 0.0));
    let tint = 0.8 + 0.4 * vnoise(i.world.xz * 0.15);
    let albedo = mix(grass.color_base.rgb, grass.color_tip.rgb, i.uv.y) * tint;
    let l = normalize(-g.sun_dir.xyz);
    var shadow = 1.0;
    if (g.shadow_opts.w > 0.5) { shadow = shadow_factor(i.world, vec3f(0.0, 1.0, 0.0), i.clip.xy); }
    // diffuse + translucency (sun through the blade) + sky + clustered lights
    let ndl = max(dot(n, l), 0.0);
    var color = albedo * g.sun_color.rgb * g.sun_dir.w * (ndl * 0.75 + 0.25) * shadow / 3.14159;
    color += albedo * mix(g.ground_color.rgb, g.sky_color.rgb, 0.7) * (0.35 + 0.65 * i.uv.y);
    let v = normalize(g.camera_pos.xyz - i.world);
    color += cluster_lights(i.clip, i.world, n, v, albedo, 0.0, 0.8);
    if (g.counts.z == 1u) { return vec4f(pow(n * 0.5 + 0.5, vec3f(2.2)), 0.0); }
    if (g.counts.z == 2u) { return vec4f(vec3f(shadow), 0.0); }
    return vec4f(finish(color, i.world), 1.0);
}
