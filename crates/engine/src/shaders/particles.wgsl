// Particles: camera-facing quads (6 vertices per instance, no vertex buffer), drawn in the blend
// pass. Soft against the opaque scene (fade where the quad cuts into geometry), fogged.
// Additive pipeline: blend One/One (glow, feeds bloom); alpha pipeline: premultiplied over.

struct Particle {
    pos_size: vec4f,  // xyz = world position, w = size (m)
    color: vec4f,     // linear rgb (HDR allowed), a = opacity
    params: vec4f,    // x = rotation (rad), y = shape (0 soft dot, 1 square, 2 spark), z = stretch, w = unused
    vel: vec4f,       // xyz = velocity (spark stretch direction)
}

@group(0) @binding(5) var scene_depth: texture_depth_multisampled_2d;
@group(1) @binding(0) var<storage, read> particles: array<Particle>;

struct POut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
    @location(2) world: vec3f,
    @location(3) @interpolate(flat) shape: f32,
}

@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> POut {
    // corners (-1,-1) (1,-1) (1,1) (-1,-1) (1,1) (-1,1) without an array (PowerVR drops draws that index one)
    let c = vec2f(select(-1.0, 1.0, vi == 1u || vi == 2u || vi == 4u), select(-1.0, 1.0, vi == 2u || vi == 4u || vi == 5u));
    let p = particles[ii];
    let r = p.params.x;
    let rc = vec2f(c.x * cos(r) - c.y * sin(r), c.x * sin(r) + c.y * cos(r));
    var right = g.cam_right.xyz;
    var up = g.cam_up.xyz;
    var half = vec2f(p.pos_size.w * 0.5);
    if (p.params.y > 1.5) {
        // spark: long axis along the screen-projected velocity
        let v = p.vel.xyz;
        let vs = vec2f(dot(v, right), dot(v, up));
        if (length(vs) > 1e-4) {
            let d = normalize(vs);
            let r2 = right * d.x + up * d.y;
            up = r2;
            right = normalize(cross(r2, normalize(g.camera_pos.xyz - p.pos_size.xyz)));
            half = vec2f(p.pos_size.w * 0.25, p.pos_size.w * 0.5 * (1.0 + p.params.z * length(vs)));
        }
    }
    let world = p.pos_size.xyz + right * rc.x * half.x + up * rc.y * half.y;
    var o: POut;
    o.clip = g.view_proj * vec4f(world, 1.0);
    o.uv = c;
    o.color = p.color;
    o.world = world;
    o.shape = p.params.y;
    return o;
}

fn lin_depth(z: f32) -> f32 {
    let n = g.time.y;
    let f = g.time.z;
    return n * f / (f - z * (f - n));
}

fn particle_alpha(i: POut) -> f32 {
    var a: f32;
    let r2 = dot(i.uv, i.uv);
    if (i.shape > 0.5 && i.shape < 1.5) {
        a = 1.0 - smoothstep(0.8, 1.0, max(abs(i.uv.x), abs(i.uv.y)));
    } else {
        a = pow(max(1.0 - r2, 0.0), 1.5);
    }
    // soft particles: fade out where the quad gets close to the scene behind it
    let scene = lin_depth(textureLoad(scene_depth, vec2i(i.clip.xy), 0));
    let me = lin_depth(i.clip.z);
    a *= clamp((scene - me) / 0.4, 0.0, 1.0);
    return a * i.color.a;
}

@fragment
fn fs_additive(i: POut) -> @location(0) vec4f {
    let a = particle_alpha(i);
    let f = fog_amount(i.world);
    return ldr_additive(vec4f(i.color.rgb * a * (1.0 - f), 0.0));
}

@fragment
fn fs_alpha(i: POut) -> @location(0) vec4f {
    let a = particle_alpha(i);
    return ldr_blended(vec4f(apply_fog(i.color.rgb, i.world), a), i.clip.xy);
}

// --- Blob shadows (BlobShadow; baked / blob shadow modes) ------------------------------------------
// Projected decals in the blend pass instead of a loop in every PBR pixel: one screen-space quad per
// blob covering the box it can darken, the pixel's world position from the scene depth, the colour
// multiplied (it lands on real shadows too, darker there: accepted, as in most games). The same
// footprint as before: the point `height` above the centre projected along the sun, fading with the
// depth below the centre, up to half the height above it (grass), not the figure's own body.
struct BOut {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(flat) blob: u32,
}

fn blob_lxz() -> vec2f {
    let l = normalize(g.sun_dir.xyz);
    return l.xz / max(-l.y, 0.25); // horizontal shift per metre of drop (sun at least ~14 deg high)
}

@vertex
fn vs_blob(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BOut {
    let b = g.blobs[2u * ii];
    let k = g.blobs[2u * ii + 1u];
    let lxz = blob_lxz();
    let hh = max(k.z, 0.2);
    let p0 = b.xz + lxz * max(k.z - hh, 0.0);
    let p1 = b.xz + lxz * (k.y + k.z);
    let lo = vec3f(min(p0.x, p1.x) - b.w, b.y - k.y, min(p0.y, p1.y) - b.w);
    let hi = vec3f(max(p0.x, p1.x) + b.w, b.y + hh, max(p0.y, p1.y) + b.w);
    var mn = vec2f(1e9);
    var mx = vec2f(-1e9);
    var behind = false;
    for (var j = 0u; j < 8u; j++) {
        let p = select(lo, hi, vec3<bool>((j & 1u) != 0u, (j & 2u) != 0u, (j & 4u) != 0u));
        let c = g.view_proj * vec4f(p, 1.0);
        behind = behind || c.w <= 1e-3;
        let ndc = c.xy / max(c.w, 1e-3);
        mn = min(mn, ndc);
        mx = max(mx, ndc);
    }
    if (behind) { // the camera is inside or next to the box: the whole screen
        mn = vec2f(-1.0);
        mx = vec2f(1.0);
    }
    mn = clamp(mn, vec2f(-1.0), vec2f(1.0));
    mx = clamp(mx, vec2f(-1.0), vec2f(1.0));
    let c = vec2f(select(0.0, 1.0, vi == 1u || vi == 2u || vi == 4u), select(0.0, 1.0, vi == 2u || vi == 4u || vi == 5u));
    var o: BOut;
    o.clip = vec4f(mix(mn, mx, c), 0.0, 1.0);
    o.blob = ii;
    return o;
}

@fragment
fn fs_blob(i: BOut) -> @location(0) vec4f {
    let z = textureLoad(scene_depth, vec2i(i.clip.xy), 0);
    var f = 0.0;
    if (z < 1.0) {
        let ndc = vec2f(i.clip.x * g.screen.z * 2.0 - 1.0, 1.0 - i.clip.y * g.screen.w * 2.0);
        let wp = g.inv_view_proj * vec4f(ndc, z, 1.0);
        let world = wp.xyz / wp.w;
        let b = g.blobs[2u * i.blob];
        let k = g.blobs[2u * i.blob + 1u];
        let d = b.xyz - world; // d.y > 0: the pixel lies below the centre
        let c = d.xz + blob_lxz() * max(d.y + k.z, 0.0);
        let q = dot(c, c) / (b.w * b.w);
        let hh = max(k.z, 0.2);
        if (q < 1.0 && d.y > -hh && d.y < k.y) {
            let r = 1.0 - smoothstep(0.3, 1.0, q);
            let below = 1.0 - clamp(d.y / k.y, 0.0, 1.0);
            let above = clamp((d.y + hh) * 2.0 / hh, 0.0, 1.0);
            f = k.x * r * below * above * (1.0 - fog_amount(world));
        }
    }
    return vec4f(vec3f(1.0 - f), 1.0);
}
