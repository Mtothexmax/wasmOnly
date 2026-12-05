//! The one renderer: forward PBR over WebGPU (via `web-sys`) into an HDR target, 4x MSAA, sun with
//! cascaded shadow maps, clustered point + spot lights, GPU/CPU culling, instanced draws sorted by
//! texture+mesh, terrain + GPU grass, views (canvas and render textures), post-processing.

#![allow(deprecated)] // glam 0.33 deprecates Mat4::perspective_rh etc. in favour of glam::camera

use crate::mesh::{MeshData, Vertex};
use crate::scene::{Camera, GlobalTransform, MeshRenderer};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use hecs::World;
use js_sys::{JsNullable, Number};
use serde::Serialize;
use std::cell::Cell;
use std::rc::Rc;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::*;

/// Startup render options (`engine::run_with`; the page URL can override: `?msaa=1`).
#[derive(Clone, Copy, Debug)]
pub struct RenderConfig {
    /// Samples per pixel of the scene targets: 4 = 4x MSAA (default), 1 = no MSAA, FXAA in the
    /// composite instead (much less bandwidth: integrated and mobile GPUs).
    pub msaa: u32,
    /// Direct output (only with `msaa: 1`): builds a second set of scene pipelines that tonemap in
    /// the fragment shader and draw the main view straight into the canvas (no HDR target, no
    /// composite pass) while nothing else of the composite is on: `settings.direct_output` and
    /// `stats.render.direct_output` / `direct_blocked`. Costs the extra pipelines at startup. URL `?direct=1|0`.
    pub direct_output: bool,
}

impl Default for RenderConfig {
    fn default() -> Self {
        RenderConfig { msaa: 4, direct_output: false }
    }
}

/// What a direct-output pipeline failure falls back to (log text).
pub(crate) const DIRECT_FALLBACK: &str = "direct output is off, the composite path renders instead";

/// Pipelines that write the scene colour target: one set for the HDR target, one (optional) for the
/// direct LDR output. Cloned per frame (JS handles).
#[derive(Clone)]
struct ScenePipes {
    /// [0] = pbr.wgsl, [sid] = surface shader `sid` (`Renderer::add_surface_shader`)
    pbr: Vec<PbrSet>,
    /// [`RICH_SID`]: the full built-in set (materials with parallax, studs, triplanar, clear coat or
    /// subsurface); [0] is then the lean one where it is ready (`settings.pbr_auto_lean`).
    rich: PbrSet,
    sky: GpuRenderPipeline,
    particle_additive: GpuRenderPipeline,
    particle_alpha: GpuRenderPipeline,
    blob: GpuRenderPipeline,
}

impl ScenePipes {
    /// The set of surface shader `sid` (0 = the built-in shading; an unknown id falls back to it).
    fn of(&self, sid: usize) -> &PbrSet {
        if sid == RICH_SID as usize {
            return &self.rich;
        }
        self.pbr.get(sid).unwrap_or(&self.pbr[0])
    }
}

/// Most surface shaders a renderer takes. Pipeline code of an opaque / alpha-tested draw: kind (0 opaque,
/// 1 opaque 2-sided, 2 mask, 3 mask 2-sided) + 4 x set index; blended draws: 2-sided + 2 x set index
/// (set index = surface shader id + 1, 0 = built-in shading).
pub const MAX_SURFACE_SHADERS: u32 = 62;
/// Pipeline-set index of built-in materials that need the full PBR shader (parallax, studs, triplanar,
/// clear coat, subsurface); every other built-in material draws with set 0 = the lean set once it is
/// ready (same pixels, far fewer registers: a PowerVR phone shaded 2.6x faster).
const RICH_SID: u8 = 63;
/// `PipeKey::surface` of the lean built-in set (`settings.pbr_lean`).
const LEAN_SET: u32 = u32::MAX;

/// The pipelines of one PBR shader module: [opaque, opaque 2-sided, alpha-test, alpha-test 2-sided, blended,
/// blended 2-sided]; depth prepass [prepass, prepass 2-sided, opaque after prepass (depth equal), 2-sided];
/// solid fade [depth only, 2-sided, blended depth-equal, 2-sided].
#[derive(Clone)]
struct PbrSet {
    pipelines: [GpuRenderPipeline; 6],
    pipeline_broken: [Rc<Cell<bool>>; 6],
    prepass: [GpuRenderPipeline; 4],
    prepass_broken: [Rc<Cell<bool>>; 4],
    fade: [GpuRenderPipeline; 4],
    fade_broken: [Rc<Cell<bool>>; 4],
}

type Built = (GpuRenderPipeline, Rc<Cell<bool>>);

impl PbrSet {
    /// Pipeline + skip flag of slot `i` (`PBR_SLOTS` order).
    fn slot_mut(&mut self, i: usize) -> (&mut GpuRenderPipeline, &Rc<Cell<bool>>) {
        match i {
            0..6 => (&mut self.pipelines[i], &self.pipeline_broken[i]),
            6..10 => (&mut self.prepass[i - 6], &self.prepass_broken[i - 6]),
            _ => (&mut self.fade[i - 10], &self.fade_broken[i - 10]),
        }
    }

    fn from_built(main: [Built; 6], pre: [Built; 4], fade: [Built; 4]) -> Self {
        PbrSet {
            pipeline_broken: std::array::from_fn(|i| main[i].1.clone()),
            pipelines: main.map(|b| b.0),
            prepass_broken: std::array::from_fn(|i| pre[i].1.clone()),
            prepass: pre.map(|b| b.0),
            fade_broken: std::array::from_fn(|i| fade[i].1.clone()),
            fade: fade.map(|b| b.0),
        }
    }
}

/// Handle of a game surface shader (`Renderer::add_surface_shader`, `Material::surface`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct SurfaceShaderId(pub u32);

/// A registered surface shader: its source and pipeline sets (HDR + direct output when that set exists).
pub(crate) struct SurfaceShader {
    pub name: String,
    pub wgsl: String,
    hdr: PbrSet,
    ldr: Option<PbrSet>,
    /// Registration number: results of a replaced shader's compiles are dropped (`pipelines::PipeKey`).
    gen: u64,
    /// `performance.now()` at registration.
    requested_ms: f64,
    /// HDR / direct-output pipelines not compiled yet (`createRenderPipelineAsync`). Until `pending` is 0
    /// every HDR flag stays set: the set is drawn whole or not at all.
    pending: u8,
    ldr_pending: u8,
    /// HDR slots that failed (bit per `PBR_SLOTS` index): skipped for good.
    failed: u16,
    /// A draw wanted the set before it was ready (logged once: "late pipeline").
    late: bool,
    /// The ready sets of the shader this one replaced (live edit): drawn until this one is ready.
    prev: Option<(PbrSet, Option<PbrSet>)>,
    module: GpuShaderModule,
    /// A direct-output set is wanted but not started yet: it is compiled once the built-in direct-output
    /// set is known to work and this shader's HDR set is ready (never next to doomed pipelines).
    ldr_wanted: bool,
    /// Pipelines of the set failed on this GPU: its materials render with the plain PBR shading.
    plain: bool,
}

impl SurfaceShader {
    /// The HDR set draws use: the previous version's while a replacement compiles.
    fn drawn_hdr(&self) -> &PbrSet {
        match &self.prev {
            Some((h, _)) if self.pending > 0 => h,
            _ => &self.hdr,
        }
    }

    fn drawn_ldr(&self) -> Option<&PbrSet> {
        match &self.prev {
            Some((_, l)) if self.pending > 0 || self.ldr_pending > 0 => l.as_ref(),
            _ => self.ldr.as_ref(),
        }
    }

    /// Something is drawn for it (ready, or the previous version while the new one compiles).
    fn drawable(&self) -> bool {
        self.pending == 0 || self.prev.is_some()
    }
}

const MSAA_PREF_KEY: &str = "wasmonly.msaa";

fn local_storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok()?
}

/// localStorage key: the GPU + browser on which the direct-output set failed to build (value =
/// `direct_gpu_key()`). Such a start skips the set (no doomed pipeline builds); a new Chrome version
/// or another GPU retries. Remove the key to retry by hand.
pub const DIRECT_FAIL_KEY: &str = "wasmonly.direct_output_failed";

thread_local! {
    /// The `direct_gpu_key()` of this start while it builds the direct-output set (not skipped). A device
    /// loss in such a session remembers the set as failed (`note_device_lost`).
    static DIRECT_ATTEMPT: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Called by the device-lost handler before it reloads: a session that built the direct-output set
/// remembers it as failed (`DIRECT_FAIL_KEY`), so the next start does not build it again. A PowerVR
/// B-series driver (Chrome 158) lost the device ~40 s after building it, on every start.
pub(crate) fn note_device_lost() {
    if let Some(key) = DIRECT_ATTEMPT.with(|d| d.borrow_mut().take()) {
        if let Some(st) = local_storage() {
            let _ = st.set_item(DIRECT_FAIL_KEY, &key);
            crate::log_warn!("direct output: device lost in a session that built its pipelines, remembered as failed (localStorage {DIRECT_FAIL_KEY})");
        }
    }
}

fn direct_gpu_key(adapter: &GpuAdapter) -> String {
    let info = js_sys::Reflect::get(adapter.as_ref(), &"info".into()).ok();
    let field = |k: &str| info.as_ref().and_then(|i| js_sys::Reflect::get(i, &k.into()).ok()).and_then(|v| v.as_string()).unwrap_or_default();
    let ua = web_sys::window().and_then(|w| w.navigator().user_agent().ok()).unwrap_or_default();
    format!("{}|{}|{}|{}|{ua}", field("vendor"), field("architecture"), field("device"), field("description"))
}

async fn sleep_ms(ms: i32) {
    let p = js_sys::Promise::new(&mut |resolve, _| {
        if let Ok(f) = js_sys::Reflect::get(&js_sys::global(), &"setTimeout".into()) {
            let _ = f.unchecked_into::<js_sys::Function>().call2(&JsValue::NULL, &resolve, &ms.into());
        }
    });
    let _ = wasm_bindgen_futures::JsFuture::from(p).await;
}

/// The player's stored MSAA choice (graphics menu), used at startup instead of the game's
/// `RenderConfig`. The URL `?msaa=` still wins.
pub fn msaa_pref() -> Option<u32> {
    local_storage()?
        .get_item(MSAA_PREF_KEY)
        .ok()??
        .parse()
        .ok()
}

/// Stores an MSAA choice for the next start (`None` = back to the game's default). The sample
/// count is baked into every pipeline and render target, so it takes effect on a page reload:
/// `reload: true` reloads right away (the game should save first).
pub fn set_msaa_pref(msaa: Option<u32>, reload: bool) {
    if let Some(s) = local_storage() {
        let _ = match msaa {
            Some(m) => s.set_item(MSAA_PREF_KEY, &if m >= 4 { 4 } else { 1 }.to_string()),
            None => s.remove_item(MSAA_PREF_KEY),
        };
    }
    if reload {
        if let Some(w) = web_sys::window() {
            // web-sys Location feature is not enabled: call location.reload() through JS
            if let Ok(loc) = js_sys::Reflect::get(&w, &"location".into()) {
                if let Ok(f) = js_sys::Reflect::get(&loc, &"reload".into()) {
                    let _ = js_sys::Function::from(f).call0(&loc);
                }
            }
        }
    }
}

/// Shader source for `samples` per pixel: the scene depth is a plain depth texture without MSAA.
pub(crate) fn ms_src(src: &str, samples: u32) -> String {
    if samples > 1 {
        return src.to_string();
    }
    src.replace("texture_depth_multisampled_2d", "texture_depth_2d")
}
const DEPTH_FORMAT: GpuTextureFormat = GpuTextureFormat::Depth24plus;
/// 16-bit shadow depth: half the bandwidth of depth32float for rendering and sampling (the ortho
/// cascade depth ranges are a few hundred metres: ~5 mm steps, below the receiver bias).
const SHADOW_FORMAT: GpuTextureFormat = GpuTextureFormat::Depth16unorm;
/// First automatic LOD switch at this multiple of the mesh's bounding radius (see `add_mesh_with_lods`).
pub const AUTO_LOD_FACTOR: f32 = 40.0;
/// Shadow cascades (layers of the shadow map array).
const MAX_CASCADES: usize = 4;

#[path = "gpu_scene.rs"]
mod gpu_scene;

/// Instance records at stable slots, one per (entity, shadow-copy) key. A record is uploaded only
/// when it changed, so the per-frame upload is the moving entities plus the 4-byte id lists (the
/// layout no longer shifts when the visible set changes).
#[derive(Default)]
struct InstancePool {
    slot_of: crate::scene::FxMap<(u64, bool), u32>,
    owner: Vec<(u64, bool)>,
    /// frame a slot was last used (0 = free)
    seen: Vec<u64>,
    free: Vec<u32>,
    /// CPU copy of the GPU buffer
    recs: Vec<InstanceRaw>,
    dirty: Vec<u32>,
    /// the GPU buffer was reallocated: upload every slot
    upload_all: bool,
    frame: u64,
}

impl InstancePool {
    fn put(&mut self, key: (u64, bool), raw: &InstanceRaw) -> u32 {
        if let Some(&s) = self.slot_of.get(&key) {
            let i = s as usize;
            self.seen[i] = self.frame;
            if bytemuck::bytes_of(&self.recs[i]) != bytemuck::bytes_of(raw) {
                self.recs[i] = *raw;
                self.dirty.push(s);
            }
            return s;
        }
        let s = match self.free.pop() {
            Some(s) => s,
            None => {
                self.recs.push(*raw);
                self.seen.push(0);
                self.owner.push(key);
                self.recs.len() as u32 - 1
            }
        };
        let i = s as usize;
        self.slot_of.insert(key, s);
        self.owner[i] = key;
        self.seen[i] = self.frame;
        self.recs[i] = *raw;
        self.dirty.push(s);
        s
    }

    /// Frees the slots no view used for a few frames (despawned or hidden entities).
    fn sweep(&mut self) {
        for i in 0..self.seen.len() {
            if self.seen[i] != 0 && self.seen[i] + 3 < self.frame {
                self.seen[i] = 0;
                self.slot_of.remove(&self.owner[i]);
                self.free.push(i as u32);
            }
        }
    }

    /// Dirty slot ranges to upload, merged across small gaps; many ranges collapse to one span.
    fn take_ranges(&mut self) -> Vec<(usize, usize)> {
        if std::mem::take(&mut self.upload_all) {
            self.dirty.clear();
            return if self.recs.is_empty() { vec![] } else { vec![(0, self.recs.len())] };
        }
        let mut d = std::mem::take(&mut self.dirty);
        d.sort_unstable();
        d.dedup();
        let mut ranges: Vec<(usize, usize)> = vec![];
        for &s in &d {
            let s = s as usize;
            match ranges.last_mut() {
                Some(r) if s <= r.1 + 4 => r.1 = s + 1,
                _ => ranges.push((s, s + 1)),
            }
        }
        if ranges.len() > 32 {
            ranges = vec![(ranges[0].0, ranges[ranges.len() - 1].1)];
        }
        d.clear();
        self.dirty = d;
        ranges
    }
}

/// How one entity is drawn, from its transform, `MeshRenderer` and material. Shared by the CPU
/// path and the GPU-driven scene so both build bit-identical records.
#[derive(Clone, Copy)]
struct Classified {
    pub raw: InstanceRaw,
    /// Faded entity that casts: the unfaded record it casts its shadow with.
    pub shadow_raw: Option<InstanceRaw>,
    /// Drawn in the blend pass (blended material or faded).
    pub blend: bool,
    /// Faded (opacity < 1) entity with a non-blended material: with `settings.solid_fade` it is
    /// drawn as its nearest surface only, then blended (see `Renderer::render_view`).
    pub solid: bool,
    pub mask: bool,
    pub casts: bool,
    /// Opacity 0: not drawn (may still cast).
    pub hidden: bool,
    /// Neither drawn nor casting: needs no GPU record.
    pub skip: bool,
    pub double_sided: bool,
    /// pipeline-set index of the surface shader (0 = built-in shading; `Material::surface`)
    pub surface: u8,
    pub ui: bool,
    pub water: bool,
    /// Material textures (base, normal, height) as a bind-group key.
    pub tex_key: (u32, u32, u32),
}

thread_local! {
    /// Surface shaders whose pipelines failed on this GPU (bit = id): their materials render with the
    /// plain built-in shading, as if `Material::surface` were `None`.
    static PLAIN_SURFACES: Cell<u64> = const { Cell::new(0) };
}

/// `Material::surface` as the pipeline-set index (0 = none / out of range / plain fallback).
fn surface_sid(mat: &Material) -> u8 {
    match mat.surface {
        Some(s) if s.0 < MAX_SURFACE_SHADERS && !mat.terrain && !mat.water && !mat.ui && PLAIN_SURFACES.with(|p| p.get() & (1u64 << s.0) == 0) => s.0 as u8 + 1,
        _ => 0,
    }
}

/// The pipeline set a material draws with: its surface shader, else [`RICH_SID`] when it uses a
/// feature the lean set lacks (the conditions match `shade()` in pbr.wgsl), else 0.
fn pipe_sid(mat: &Material) -> u8 {
    let sid = surface_sid(mat);
    if sid > 0 || mat.terrain || mat.water || mat.ui {
        return sid;
    }
    let plastic = !mat.unlit;
    let tri = mat.triplanar.as_ref().is_some_and(|t| t.tile > 0.0);
    let parallax = mat.height_texture.is_some() && mat.parallax > 0.0;
    let studs = mat.studs.as_ref().is_some_and(|st| st.pitch_uv > 0.0);
    let brdf = plastic && (mat.subsurface > 0.0 || mat.clearcoat > 0.0);
    if tri || parallax || studs || brdf { RICH_SID } else { 0 }
}

fn classify(model: &Mat4, mr: &MeshRenderer, mat: &Material, shadows_on: bool) -> Classified {
    let mat_blend = mat.alpha_mode == AlphaMode::Blend;
    // per-entity fade: drawn blended, shadow stays as the material would cast it
    let faded = mr.opacity < 0.999 && !mat.water && !mat.terrain && !mat.ui;
    let hidden = faded && mr.opacity <= 0.001;
    let casts = mr.cast_shadows && (!mat_blend || mat.blend_casts_shadow) && shadows_on;
    let shading = if mat.terrain { -1.0 } else if mat.water { 3.0 } else if mat.ui { 2.0 } else if mat.unlit { 1.0 } else { 0.0 };
    let cast_alpha = match mat.alpha_mode {
        AlphaMode::Opaque => 0.0,
        AlphaMode::Mask(c) => c.clamp(0.001, 1.0),
        AlphaMode::Blend => -1.0,
    };
    let alpha = if faded { -1.0 } else { cast_alpha };
    // Normal matrix = inverse transpose of the upper 3x3 (the shaders only use that part).
    let normal = Mat4::from_mat3(glam::Mat3::from_mat4(*model).inverse().transpose());
    // the shaders use only its 3x3: column 3 and the w row carry plastic parameters
    // (col 3 = subsurface colour (r < 0: albedo) + amount, [0].w = clear coat, [1].w = coat roughness)
    let mut normal = normal.to_cols_array_2d();
    let plastic = !mat.terrain && !mat.water && !mat.ui && !mat.unlit;
    let (ss, cc) = if plastic { (mat.subsurface.clamp(0.0, 1.0), mat.clearcoat.clamp(0.0, 1.0)) } else { (0.0, 0.0) };
    normal[3] = match mat.subsurface_color {
        Some(c) => [c.x, c.y, c.z, ss],
        None => [-1.0, 0.0, 0.0, ss],
    };
    normal[0][3] = cc;
    normal[1][3] = mat.clearcoat_roughness.clamp(0.02, 1.0);
    normal[2][3] = mat.impostor_views as f32; // impostor card: views in the atlas
    let raw = InstanceRaw {
        model: model.to_cols_array_2d(),
        normal,
        base_color: (mat.base_color * Vec4::new(1.0, 1.0, 1.0, if faded { mr.opacity.max(0.0) } else { 1.0 })).into(),
        emissive_metallic: if mat.terrain {
            mat.terrain_params
        } else if mat.water {
            mat.emissive.extend(mat.water_foam).into()
        } else {
            mat.emissive.extend(mat.metallic).into()
        },
        params: [mat.roughness, if mat.water { mat.water_clarity } else { mat.checker }, shading, alpha],
        maps: if mat.terrain {
            mat.terrain_tiling
        } else if mat.water {
            [mat.water_vertex_spacing, mat.wave_height, mat.water_chop, mat.wave_scale]
        } else {
            [
                if mat.normal_texture.is_some() { mat.normal_scale } else { 0.0 },
                if mat.height_texture.is_some() { mat.displacement } else { 0.0 },
                if mat.height_texture.is_some() { mat.parallax } else { 0.0 },
                mat.bend.max(0.0),
            ]
        },
        // a surface shader reads its two parameter vectors from the stud slots (studs are off there)
        studs: match (&mat.studs, plastic || mat.unlit) {
            _ if surface_sid(mat) > 0 => mat.surface_params[0],
            (Some(st), true) if st.pitch_uv > 0.0 => [1.0 / st.pitch_uv, st.height.max(0.0), st.r_base.max(0.0), st.r_top.clamp(0.0, st.r_base.max(0.0))],
            _ => [0.0; 4],
        },
        studs2: match &mat.studs {
            _ if surface_sid(mat) > 0 => mat.surface_params[1],
            Some(st) => [st.bevel.clamp(0.0, st.height.max(0.0)), st.strength.clamp(0.0, 1.0), st.up_only as u32 as f32, 0.0],
            None => [0.0; 4],
        },
        tri: {
            let (tile, sharp) = match &mat.triplanar {
                Some(t) if t.tile > 0.0 && !mat.terrain && !mat.water && !mat.ui => (t.tile, t.sharpness.max(1.0)),
                _ => (0.0, 0.0),
            };
            let (fs, fe) = match mat.parallax_fade {
                Some([a, b]) if b > 0.0 => (a.max(0.0).min(b - 0.01), b),
                _ => (0.0, 0.0),
            };
            [tile, sharp, fs, fe]
        },
    };
    let shadow_raw = (faded && casts).then(|| {
        let mut r = raw;
        r.base_color = mat.base_color.into();
        r.params[3] = cast_alpha;
        r
    });
    Classified {
        raw,
        shadow_raw,
        blend: mat_blend || faded,
        // alpha-tested materials stay classic: the depth-only pass has no discard (cut-outs would occlude)
        solid: faded && !mat_blend && !mat.water && !mat.terrain && !mat.ui && !matches!(mat.alpha_mode, AlphaMode::Mask(_)),
        mask: matches!(mat.alpha_mode, AlphaMode::Mask(_)),
        casts,
        hidden,
        skip: hidden && !mr.cast_shadows,
        double_sided: mat.double_sided,
        surface: pipe_sid(mat),
        ui: mat.ui,
        water: mat.water,
        tex_key: (
            mat.texture.map(|t| t.0 + 1).unwrap_or(0),
            mat.normal_texture.map(|t| t.0 + 1).unwrap_or(u32::MAX),
            mat.height_texture.map(|t| t.0 + 1).unwrap_or(u32::MAX),
        ),
    }
}

/// Content of one shadow-map layer: matrix, light-space sphere it covers, caster hash.
#[derive(Clone, Copy, Default)]
struct ShadowLayer {
    valid: bool,
    mat: Mat4,
    texel: f32,
    dir: Vec3,
    center: Vec3,
    radius: f32,
    content: u64,
    frame: u64,
    /// Light view, half size and depth range the layer was rendered with (casters touching it).
    lv: Mat4,
    half: f32,
    depth: f32,
    /// GPU-driven path: a caster touching the layer changed since it was rendered.
    dirty: bool,
    /// Static shadow cache: the layer's static copy holds the static casters for `mat`, and
    /// whether a static caster touching the layer changed since.
    static_ok: bool,
    static_dirty: bool,
    /// CPU path: hash of the casters whose shadow lands in the cascade's own depth slice.
    near: u64,
    /// Texel rect (x, y, w, h) the dynamic casters were drawn into last time: restored from the
    /// static copy before they are drawn again (their old shadow must go).
    dyn_rect: Option<[u32; 4]>,
}
/// Uniform slot stride for per-cascade matrices (minUniformBufferOffsetAlignment).
const CASCADE_SLOT: u32 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct MeshId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct MaterialId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct TextureId(pub u32);

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Material {
    pub name: String,
    /// Linear RGBA.
    pub base_color: Vec4,
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: Vec3,
    pub texture: Option<TextureId>,
    /// World-space checker frequency; 0 = off.
    pub checker: f32,
    pub unlit: bool,
    /// Screen-like surface (world panels): texture * base_color, no lighting, no tonemapping.
    pub ui: bool,
    /// How `base_color.a * texture.a` is used (see [`AlphaMode`]).
    pub alpha_mode: AlphaMode,
    /// Render both faces (leaves, grass cards, glass panes). Back faces get a mirrored normal.
    pub double_sided: bool,
    /// Tangent-space normal map (linear texture, e.g. [`crate::texgen::TexGen::normal_map`]).
    pub normal_texture: Option<TextureId>,
    /// Normal-map strength (1 = as authored).
    pub normal_scale: f32,
    /// Height map (linear, white = high) used by `displacement` and `parallax`.
    pub height_texture: Option<TextureId>,
    /// Vertex displacement along the normal in mesh units, centred on height 0.5. Needs a
    /// tessellated mesh (`MeshData::grid`). Shadows use the undisplaced mesh.
    pub displacement: f32,
    /// Parallax occlusion mapping depth in UV units (≈ 0.02–0.08). Per pixel, works on low-poly meshes.
    pub parallax: f32,
    /// Water surface (see [`Material::water`]): `base_color` = deep colour, `emissive` = shallow colour.
    pub water: bool,
    /// `AlphaMode::Blend` materials normally cast no shadow; true = cast it as if opaque (glass
    /// that should still shade the ground, faded walls).
    pub blend_casts_shadow: bool,
    /// Water: wave height (world units) and wave frequency scale.
    pub wave_height: f32,
    pub wave_scale: f32,
    /// Water: Gerstner choppiness 0..1.5 (sharp crests, horizontal motion, crest foam).
    pub water_chop: f32,
    /// Water: metres of water after which ~63% of the light is absorbed (clear pool 6, sea 2, murky pond 0.6).
    pub water_clarity: f32,
    /// Water: foam amount at the shore and on crests (0 = none).
    pub water_foam: f32,
    /// Water: vertex spacing (m) of the mesh near the camera; `spawn_water`/`spawn_ocean` build
    /// meshes this dense, and vertex waves shorter than ~2 spacings are left to the pixel shader.
    pub water_vertex_spacing: f32,
    /// Terrain splat shading: `texture` = 2x2 layer atlas, `normal_texture` = splat map (RGBA
    /// weights), UVs from world XZ. Set up by `Ctx::set_terrain`.
    pub terrain: bool,
    /// Terrain: (local corner x, local corner z, 1 / size, unused) — updated by the engine.
    pub terrain_params: [f32; 4],
    /// Terrain: metres per texture tile for each layer.
    pub terrain_tiling: [f32; 4],
    /// Lean away from the pushers (`Renderer::set_pushers`): horizontal offset per metre of height
    /// above the instance origin at full push (1 = 45°, capped at 0.85). Tall grass, tufts, reeds,
    /// bushes. Vertex shader only: no CPU upload per frame; shadows and culling bounds stay unbent.
    pub bend: f32,
    /// Cheap subsurface look (0..1, lit materials): wrap diffuse (the sun's terminator softens
    /// and light reaches a bit into the shade) plus thin back-light translucency. ALU only.
    pub subsurface: f32,
    /// Colour of the light scattered through (default: the albedo; darker/saturated for ABS).
    pub subsurface_color: Option<Vec3>,
    /// Clear coat (0..1): a second, sharp GGX lobe (F0 0.04) over the base, e.g. ABS plastic or
    /// lacquer. Also reflects the sky in `render.ambient_specular`.
    pub clearcoat: f32,
    /// Roughness of the coat (default 0.06).
    pub clearcoat_roughness: f32,
    /// Impostor card (set by [`Renderer::bake_impostor`]): number of baked azimuths in the atlas
    /// (0 = normal mesh). The vertex shader turns the card around the model's up axis toward the
    /// camera (shadows: toward the sun) and picks the nearest view's atlas cell.
    pub impostor_views: u32,
    /// Analytic LEGO studs (`StudRelief`): per pixel the view ray is cast against the neighbouring
    /// stud cylinders of a grid in the material's UVs; the hit's normal and UV replace the surface's,
    /// so a flat plate shows standing studs (silhouette inside the plate, bevel, soft contact shade).
    pub studs: Option<StudRelief>,
    /// World-space triplanar mapping (`Triplanar`): base colour, normal map and parallax are
    /// projected along x, y and z from the world position and blended by the normal, so round
    /// meshes (bushes, rocks) need no UVs and show no seams. Replaces the mesh UVs for those three
    /// maps (studs are ignored; vertex displacement and alpha-tested shadows still use the mesh UVs).
    pub triplanar: Option<Triplanar>,
    /// `[start, end]` camera distance in metres over which the parallax depth fades to flat; it
    /// also fades where one pixel covers more than ~1/40 of a tile (no shimmer far away or at
    /// grazing angles). `None` = full depth everywhere.
    pub parallax_fade: Option<[f32; 2]>,
    /// Game surface shader (`Renderer::add_surface_shader`): its WGSL `surface()` function replaces the
    /// texture / normal-map / parallax / studs / triplanar block of the PBR shading (lighting, shadows,
    /// fog and tonemap stay the engine's). Ignored on terrain, water and UI materials.
    pub surface: Option<SurfaceShaderId>,
    /// Two free parameter vectors for the surface shader (`SurfaceIn::params0` / `params1`).
    pub surface_params: [[f32; 4]; 2],
}

/// [`Material::triplanar`]: projection scale and blend.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Triplanar {
    /// Metres per texture tile (the parallax depth `Material::parallax` stays in tile units).
    pub tile: f32,
    /// Blend weight exponent of |normal| per axis: 1 = soft wide blend, 4 = default, 8+ = sharp.
    pub sharpness: f32,
}

impl Triplanar {
    /// `tile` metres per tile, sharpness 4.
    pub fn new(tile: f32) -> Self {
        Self { tile, sharpness: 4.0 }
    }
}

/// Stud grid for [`Material::studs`]. Sizes are in stud units (1 = one stud pitch); the grid is
/// aligned to the UVs (stud centres at (i + 0.5) * pitch_uv). The UV mapping should be uniform
/// (world UVs, same scale in u and v). Quality: `render.stud_relief` (0 off, 1 = 3x3, 2 = 5x5).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct StudRelief {
    /// UV units per stud (world UVs of 1 per metre with an 8 mm stud: 0.008).
    pub pitch_uv: f32,
    /// Stud height (LEGO: 1.7 / 8 ≈ 0.22).
    pub height: f32,
    /// Radius at the foot (LEGO: 2.4 / 8 = 0.30).
    pub r_base: f32,
    /// Radius of the flat cap; the bevel is a cone from `r_base` to `r_top` over the top `bevel`.
    pub r_top: f32,
    pub bevel: f32,
    /// 0..1: how much the stud normal replaces the surface normal (1 = fully).
    pub strength: f32,
    /// Only faces whose (shading) normal points up (> 0.5): plates whose sides share the material.
    pub up_only: bool,
}

impl Default for StudRelief {
    fn default() -> Self {
        Self { pitch_uv: 1.0, height: 0.22, r_base: 0.30, r_top: 0.272, bevel: 0.025, strength: 1.0, up_only: true }
    }
}

impl StudRelief {
    /// LEGO proportions with `pitch_uv` UV units per stud.
    pub fn lego(pitch_uv: f32) -> Self {
        Self { pitch_uv, ..Default::default() }
    }
}

/// Transparency of a material (glTF semantics).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub enum AlphaMode {
    /// Alpha ignored.
    #[default]
    Opaque,
    /// Alpha test: pixels with alpha < cutoff are discarded (foliage, fences, decals). Writes
    /// depth, casts cut-out shadows, batches and GPU-culls like opaque geometry.
    Mask(f32),
    /// Alpha blending (water, glass, glows, smoke). Drawn after all opaque geometry, sorted back
    /// to front per instance, no depth write, no shadow.
    Blend,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_color: Vec4::ONE,
            metallic: 0.0,
            roughness: 0.6,
            emissive: Vec3::ZERO,
            texture: None,
            checker: 0.0,
            unlit: false,
            ui: false,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            normal_texture: None,
            normal_scale: 1.0,
            height_texture: None,
            displacement: 0.0,
            parallax: 0.0,
            water: false,
            blend_casts_shadow: false,
            wave_height: 0.0,
            wave_scale: 1.0,
            water_chop: 0.6,
            water_clarity: 2.0,
            water_foam: 1.0,
            water_vertex_spacing: 0.25,
            terrain: false,
            terrain_params: [0.0, 0.0, 1.0, 0.0],
            terrain_tiling: [6.0; 4],
            bend: 0.0,
            subsurface: 0.0,
            subsurface_color: None,
            clearcoat: 0.0,
            clearcoat_roughness: 0.06,
            impostor_views: 0,
            studs: None,
            triplanar: None,
            parallax_fade: None,
            surface: None,
            surface_params: [[0.0; 4]; 2],
        }
    }
}

impl Material {
    /// sRGB hex color (e.g. 0xff8800) -> linear material.
    pub fn color(hex: u32) -> Self {
        Self {
            base_color: srgb_hex(hex),
            ..Default::default()
        }
    }
    pub fn rough(mut self, r: f32) -> Self {
        self.roughness = r;
        self
    }
    pub fn metal(mut self, m: f32) -> Self {
        self.metallic = m;
        self
    }
    pub fn glow(mut self, e: Vec3) -> Self {
        self.emissive = e;
        self
    }
    /// Alpha blending with the given opacity (multiplies `base_color.a`).
    pub fn transparent(mut self, opacity: f32) -> Self {
        self.alpha_mode = AlphaMode::Blend;
        self.base_color.w *= opacity;
        self
    }
    /// Alpha test (cut-out) at `cutoff`, double-sided — the usual foliage setup.
    pub fn cutout(mut self, cutoff: f32) -> Self {
        self.alpha_mode = AlphaMode::Mask(cutoff);
        self.double_sided = true;
        self
    }
    pub fn two_sided(mut self) -> Self {
        self.double_sided = true;
        self
    }
    /// Normal map with strength.
    pub fn normal_map(mut self, tex: Option<TextureId>, strength: f32) -> Self {
        self.normal_texture = tex;
        self.normal_scale = strength;
        self
    }
    /// Analytic stud relief (see [`StudRelief`]).
    pub fn studs(mut self, studs: StudRelief) -> Self {
        self.studs = Some(studs);
        self
    }
    /// Height map driving parallax occlusion mapping (`parallax` in UV units).
    pub fn parallax_map(mut self, height: Option<TextureId>, parallax: f32) -> Self {
        self.height_texture = height;
        self.parallax = parallax;
        self
    }
    /// Height map driving vertex displacement (`amount` in mesh units; use a `MeshData::grid` mesh).
    pub fn displace(mut self, height: Option<TextureId>, amount: f32) -> Self {
        self.height_texture = height;
        self.displacement = amount;
        self
    }
    /// Water surface: Gerstner waves + ripples, refraction with depth absorption (`shallow` ->
    /// `deep` sRGB hex), caustics, screen-space reflections over the sky, sun specular, subsurface
    /// glow, shore + crest foam. Drawn in the blend pass. Spawn it with `ctx.spawn_water` (bounded)
    /// or `ctx.spawn_ocean` (endless) so the mesh is dense enough for the vertex waves; tune
    /// `wave_height`, `wave_scale`, `water_chop`, `water_clarity`, `water_foam`.
    pub fn water(deep: u32, shallow: u32) -> Self {
        Self {
            name: "water".into(),
            base_color: srgb_hex(deep),
            emissive: srgb_hex(shallow).truncate(),
            roughness: 0.05,
            alpha_mode: AlphaMode::Blend,
            water: true,
            wave_height: 0.035,
            wave_scale: 1.0,
            water_chop: 0.6,
            water_clarity: 2.0,
            water_foam: 1.0,
            ..Default::default()
        }
    }
}

pub fn srgb_hex(hex: u32) -> Vec4 {
    let c = |s: u32| ((hex >> s) & 0xff) as f32 / 255.0;
    let lin = |x: f32| {
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    };
    Vec4::new(lin(c(16)), lin(c(8)), lin(c(0)), 1.0)
}

fn default_bake_margin() -> f32 {
    0.5
}
fn default_bake_taps() -> u32 {
    1
}
fn default_shadow_map_size() -> u32 {
    2048
}

fn default_blob_opacity() -> f32 {
    0.6
}

/// How sun shadows are made (`RenderSettings::shadow_mode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShadowMode {
    /// Cascaded shadow maps of every caster (`shadow_cascades`, PCF 3x3).
    #[default]
    Realtime,
    /// One shadow map over the whole shadow range, sampled with a single hardware-filtered tap per
    /// pixel. Its static casters are baked into a cached copy (re-baked when the camera leaves the
    /// `shadow_bake_margin` or a static caster changes); moving casters are drawn over a restored
    /// rect of it. Entities with `BlobShadow` (and their children) cast a soft blob instead.
    Baked,
    /// No shadow map at all: only the `BlobShadow` blobs.
    Blob,
}

#[derive(Clone, Debug, Serialize, serde::Deserialize)]
pub struct RenderSettings {
    /// Realtime (cascades) / baked (static map + blob shadows) / blob (blobs only).
    #[serde(default)]
    pub shadow_mode: ShadowMode,
    /// Baked mode: the map covers the view's shadow range plus this fraction around it, so walking
    /// re-bakes only when the camera leaves that margin.
    #[serde(default = "default_bake_margin")]
    pub shadow_bake_margin: f32,
    /// Baked mode: compare taps per pixel. 0 = one plain texel read (`textureLoad`, no compare sampler,
    /// hard pixelated edges; for GPUs that emulate depth-compare filtering), 1 = one hardware-filtered tap
    /// (2x2 PCF, visible texel steps on close-up shadow edges), 4 = the realtime 3x3 PCF (soft, still one map).
    #[serde(default = "default_bake_taps")]
    pub shadow_bake_taps: u32,
    /// Shadow-map resolution per layer (512..4096, rounded to a power of two; default 2048). Changing it
    /// reallocates the maps and re-renders them. A smaller baked map (one map over the whole range)
    /// means less memory traffic per lookup on a tiler, with coarser texels.
    #[serde(default = "default_shadow_map_size")]
    pub shadow_map_size: u32,
    /// Blob shadows: darkness at the centre (0..1, x `BlobShadow::opacity`). The decal multiplies the
    /// whole colour (sun, ambient, lights), so it reads darker than the old sun-term-only blob.
    #[serde(default = "default_blob_opacity")]
    pub blob_opacity: f32,
    /// Direction the sunlight travels (normalised on use).
    pub sun_dir: Vec3,
    pub sun_color: Vec3,
    pub sun_intensity: f32,
    pub sky_color: Vec3,
    pub ground_color: Vec3,
    /// Linear clear color.
    pub clear_color: Vec3,
    pub shadows: bool,
    /// Sun shadows reach this far from the camera (m), split into `shadow_cascades` cascades.
    pub shadow_distance: f32,
    /// 1..4 cascaded shadow maps (2048² each).
    pub shadow_cascades: u32,
    /// Split distribution: 0 = linear, 1 = logarithmic.
    pub shadow_split_lambda: f32,
    /// A moving sun (day cycle) re-snaps the shadow-map texel grid every frame, so shadow edges
    /// shimmer. The shadow projection therefore follows the light in steps of this many degrees
    /// (lighting itself stays continuous); 0 = follow every frame.
    pub shadow_step_deg: f32,
    /// Cross-fade between the old and new shadow direction at each step (ms; 0 = jump). Renders the
    /// cascades twice while fading (a second shadow-map set is allocated on first use).
    pub shadow_fade_ms: f32,
    /// Shadow cache: a cascade is re-rendered only when its matrix or its casters changed. Far
    /// cascades (1..) are fitted with a margin and reused while the camera moves inside it; when
    /// only casters moved, they refresh every `shadow_refresh` frames (cascade 0 every frame).
    pub shadow_cache: bool,
    /// Static shadow cache (GPU-driven path, with `shadow_cache`): each cascade keeps a copy with
    /// only the static casters. When only dynamic casters (moved or deformed in the last 10 s:
    /// heroes, NPCs, physics bodies) changed, the cascade is that copy plus the dynamic casters drawn
    /// on top, instead of every caster again (a walking hero in a forest: thousands of trees).
    pub shadow_static_cache: bool,
    /// Cascade transitions (the last 15% of each cascade) pick one of the two cascades per pixel with
    /// a fixed dither pattern instead of blending both: every pixel does one shadow lookup (4 taps)
    /// instead of two inside the bands. Shows as a fine stipple on soft shadow edges there.
    pub shadow_dither: bool,
    /// Depth prepass for opaque geometry (GPU path): every opaque draw first writes depth only,
    /// then shades with depth-equal, so each visible pixel runs the full PBR shader once instead of
    /// once per overlapping surface (foliage).
    pub depth_prepass: bool,
    /// Frames between refreshes of cascades 1, 2, 3 when only their casters changed.
    pub shadow_refresh: [u32; 3],
    /// Extra radius of cascades 1.. with the cache on (fraction), so a cached map still covers the
    /// slice after the camera moved.
    pub shadow_margin: f32,
    /// Light clusters cover depths up to this distance (lights beyond use the last slice).
    pub light_cluster_far: f32,
    /// Cull on the GPU (compute) and draw with drawIndexedIndirect (needs indirect-first-instance).
    pub gpu_culling: bool,
    /// Hi-Z occlusion culling inside the GPU culling pass (previous frame's depth).
    pub occlusion_culling: bool,
    /// Hi-Z occlusion culling only runs when the opaque candidates add up to at least this many
    /// triangles: building the depth pyramid costs a fixed ~0.4 ms of GPU time at 1440p, more than
    /// culling a small scene can save (early-Z already rejects the hidden fragments).
    pub occlusion_min_triangles: u32,
    /// Hi-Z switches itself off (5 s, doubled per failed probe up to 60 s) when it culls less than this fraction of the opaque
    /// candidates (averaged over 1 s; a top-down view hides little), then probes again. 0 = never.
    pub occlusion_min_ratio: f32,
    /// Back-pressure (`crate::pacing`): a frame is not rendered (simulation and input still run) while
    /// the oldest unfinished one is more than `max_frames_in_flight - 1` frame slots behind its expected
    /// completion (learned baseline + jitter of `onSubmittedWorkDone`), so the GPU queue cannot grow
    /// (input lag, compositor drops). 64 queued frames are the hard cap. 0 = no limit.
    pub max_frames_in_flight: u32,
    /// Optional upper limit on top of the automatic frame pacing (0 = none): frames are drawn on every Nth display refresh, N the smallest whole
    /// divisor that keeps the rate at or below `max_fps` (45 on 90 Hz = every 2nd, 30 on 60 Hz = every
    /// 2nd, 45 on 120 Hz = every 3rd = 40). Phase-locked to the measured refresh, so a device that
    /// almost makes the full rate shows an even cadence instead of 1/2/1 vsync judder. The skipped
    /// refreshes run nothing (simulation catches up with fixed steps, drawn interpolated).
    /// `stats.time`: `refresh_hz`, `frame_interval`.
    pub max_fps: f32,
    /// How entities with `MeshRenderer::opacity` < 1 are drawn. false: every face blended
    /// (back and inner faces show). true: like a 2D image whose alpha is turned down: only the
    /// nearest surface of the faded entities per pixel (culling as the material says), blended
    /// once with its opacity. Costs a depth-only copy + prepass while something is faded; blended
    /// materials (glass), water and render textures keep the classic path. Blended things behind a
    /// faded entity (particles, water) are hidden by it.
    pub solid_fade: bool,
    /// World-space offset added to the camera position (flicker detection: tiny shifts between
    /// screenshots reveal z-fighting and shimmering).
    pub camera_jitter: Vec3,
    /// Freeze the shader clock (water animation) so consecutive screenshots are comparable.
    pub freeze_time: bool,
    /// Relative change of the camera near plane. Moves depth values only, never pixel positions:
    /// the image stays identical except where two surfaces tie in depth (z-fighting flips).
    pub depth_jitter: f32,
    /// Draw opaque instances in reverse order (flicker scan: exact depth ties change their winner).
    pub reverse_draw_order: bool,
    /// 0 = lit, 1 = normals, 2 = shadow term, 3 = shadow cascade, 4 = lights per cluster (heatmap),
    /// 5 = base texture x colour, no lighting (what shading costs).
    pub debug_view: u32,
    /// Max anisotropy of the colour sampler (1..16; default 8). A change rebuilds the material bind groups.
    pub anisotropy: u32,
    /// A/B test: draw built-in PBR materials with pipelines compiled without parallax, studs, triplanar
    /// and the clear-coat / subsurface BRDF (override `LEAN`; compiled asynchronously on first use, the
    /// full set draws until then). Main view, HDR path (not the direct-output set).
    pub pbr_lean: bool,
    /// Built-in materials that use none of parallax, studs, triplanar, clear coat and subsurface draw
    /// with the lean set once it is ready (identical pixels; the uber-shader's registers made a PowerVR
    /// phone shade 2.6x slower). The others keep the full set. Default true; false = A/B.
    pub pbr_auto_lean: bool,
    /// Clustered point / spot lights in the lean set (default true). false compiles the light loop out
    /// of it: lean-set materials then ignore every clustered light (a game without lights, or one that
    /// accepts that on a phone; fewer registers). Changing it rebuilds the lean set (async).
    pub pbr_lean_lights: bool,
    // ---- atmosphere ----
    /// Draw the gradient sky (otherwise `clear_color`).
    pub sky: bool,
    pub sky_zenith: Vec3,
    pub sky_horizon: Vec3,
    /// Angular radius of the sun disk (degrees, 0 = none).
    pub sun_size_deg: f32,
    /// Exponential fog density per metre (0 = off).
    pub fog_density: f32,
    /// Height fog: density falls off with exp(-falloff * height). 0 = uniform fog.
    pub fog_height_falloff: f32,
    /// No fog closer than this (m).
    pub fog_start: f32,
    /// Maximum fog opacity (keeps far objects faintly visible).
    pub fog_max: f32,
    /// Fixed fog colour; None = the sky colour towards the horizon (fog blends into the sky).
    pub fog_color: Option<Vec3>,
    // ---- sky + day/night (see `crate::sky`) ----
    /// 0 = gradient (`sky_zenith`/`sky_horizon`), 1 = physically based atmosphere (follows the sun).
    pub sky_mode: u32,
    /// Atmosphere brightness (sun irradiance in scene units).
    pub atmosphere_intensity: f32,
    /// Cloud coverage 0..1 (0 = no clouds) and drift speed.
    pub clouds: f32,
    pub cloud_speed: f32,
    /// Star brightness at night (0 = none).
    pub stars: f32,
    /// Time of day in hours (0..24). With `day_cycle` it places sun + moon and drives the lighting.
    pub time_of_day: f32,
    /// Let `time_of_day` drive sun/moon direction, light colour and intensity, ambient and sky.
    /// Overwrites `sun_dir`, `sun_color`, `sun_intensity`, `sky_color`, `ground_color`, `sky_zenith`, `sky_horizon`
    /// (dim the lighting indoors with `sun_scale` / `ambient_scale`, which the cycle leaves alone).
    pub day_cycle: bool,
    /// Real-time minutes per 24 h of game time (0 = the clock stands still). Follows the simulation clock.
    pub day_length_minutes: f32,
    /// Sunrise direction (degrees around Y from +X) and the sun's height at noon (degrees).
    pub sun_azimuth_deg: f32,
    pub sun_max_elevation_deg: f32,
    /// Sun intensity at noon (the cycle scales it by the atmosphere's transmittance).
    pub daylight_intensity: f32,
    /// Moon brightness (moonlight, disk, moonlit sky).
    pub moon_intensity: f32,
    /// Brighten the image at night (exposure x up to 2.6).
    pub day_cycle_exposure: bool,
    /// Multiplier on the directional light (sun or moon) as it reaches the shaders, applied after
    /// the day cycle: dim it indoors (0..1) without touching the sky. Default 1.
    pub sun_scale: f32,
    /// Multiplier on the ambient light (`sky_color`, `ground_color`) as it reaches the shaders,
    /// applied after the day cycle (indoors, caves). The sky itself keeps its colours. Default 1.
    pub ambient_scale: f32,
    /// Ambient specular on lit opaque materials (0..1, default 0 = diffuse-only ambient): the
    /// ambient sky/ground colours reflected with a split-sum fresnel, fading with roughness. Shiny
    /// plastic (roughness ~0.2) gets its rim and sky sheen outside the sun's highlight.
    pub ambient_specular: f32,
    /// Measuring only (`gpu_ab` on a phone): bit mask of lit-shading parts the opaque / mask shader
    /// skips, to find what the lit path costs. 1 = tangent frame + normal map, 2 = clustered lights,
    /// 4 = sun GGX specular (Lambert only), 8 = sun shadow lookup, 16 = fog, 32 = hemisphere ambient.
    /// 0 = normal shading. Runtime branches: shows the work, not the register cost.
    #[serde(default)]
    pub shade_skip: u32,
    /// Quality of `Material::studs` (analytic stud relief): 0 = off (flat plate, studs only as the
    /// material's colour/normal maps), 1 = 3x3 neighbour studs per pixel (phones), 2 = 5x5 (default;
    /// needed for grazing views where the ray crosses more than one stud).
    pub stud_relief: u32,
    /// Lens flare when looking towards the sun (glow, starburst, coloured ghosts); 0 = off. Hidden
    /// by anything in front of the sun disk (objects, clouds).
    pub lens_flare: f32,
    /// Skybox image (`ctx.load_skybox`): blend over the procedural sky by day / by night (0..1),
    /// rotation around Y, brightness.
    pub skybox_blend: f32,
    pub skybox_night_blend: f32,
    pub skybox_rotation_deg: f32,
    pub skybox_intensity: f32,
    // ---- water ----
    /// Screen-space reflections on water (off = sky only).
    pub water_ssr: bool,
    /// Refraction strength (screen-space distortion of what is below the surface).
    pub water_refraction: f32,
    /// Caustics brightness on the ground below water.
    pub water_caustics: f32,
    // ---- post-processing ----
    pub exposure: f32,
    /// Bloom chain (prefilter, down + up passes from quarter resolution). Off: no bloom pass runs,
    /// the composite skips its bloom tap and the chain's textures shrink to a 1x1 placeholder
    /// (reallocated when it is switched on again).
    pub bloom: bool,
    /// FXAA in the composite when the canvas has no MSAA (`RenderConfig { msaa: 1 }`); no effect
    /// with MSAA. Off: the composite takes one scene sample per pixel instead of FXAA's ~9 taps
    /// (high-DPI phones: sharper small text, less work per pixel).
    pub fxaa: bool,
    /// Use the direct output when the game started with `RenderConfig { msaa: 1, direct_output: true }`
    /// and the frame allows it (no bloom, FXAA, depth darkening, lens flare, grade, grain, masking
    /// vignette, debug view, water or GPU grass in the main view). Default true.
    pub direct_output: bool,
    pub bloom_intensity: f32,
    /// HDR brightness above which pixels bloom (soft knee below).
    pub bloom_threshold: f32,
    pub bloom_knee: f32,
    /// Weight of the coarse bloom levels (wider glow).
    pub bloom_radius: f32,
    /// Depth darkening (unsharp-masked depth buffer): darkens creases and contact areas. 0 = off.
    pub depth_darkening: f32,
    /// Sample radius in pixels per 1000 px of screen height at 1 m distance.
    pub depth_darkening_radius: f32,
    /// Depth differences beyond this (m) are silhouettes, not creases.
    pub depth_darkening_range: f32,
    /// Vignette strength. With `vignette_radius` 0 the classic radial darkening; with a radius > 0 a
    /// masking vignette: `vignette_color` blended in beyond `radius` (fraction of the half height)
    /// over `softness`; `roundness` 1 = circular on any aspect, 0 = follows the screen rectangle.
    pub vignette: f32,
    pub vignette_color: [f32; 3],
    pub vignette_radius: f32,
    pub vignette_softness: f32,
    pub vignette_roundness: f32,
    pub saturation: f32,
    /// Colour grading after tonemapping (white balance, lift/gamma/gain, contrast, split toning,
    /// presets). Default neutral.
    pub grade: crate::post::Grade,
    /// Film grain (0 = off, ~0.3 subtle): animated per frame, stronger in the darks.
    pub grain: f32,
    /// Grain cell size in device pixels (canvas at full resolution): at `render_scale` 0.5 a size of 2 is one
    /// rendered pixel; below that a cell cannot be finer than one rendered pixel.
    pub grain_size: f32,
    /// Draw particle systems.
    pub particles: bool,
    /// Draw GPU grass (needs a terrain; tune with the `grass` command / `renderer.grass_settings()`).
    pub grass: bool,
    // ---- resolution ----
    /// Scene resolution relative to the canvas (0.4..1). The composite pass upscales; the HUD stays sharp.
    pub render_scale: f32,
    /// Adjust `render_scale` automatically to stay inside `frame_budget_ms` of GPU time.
    pub auto_resolution: bool,
    /// GPU milliseconds per frame the adaptive resolution aims to stay under (60 Hz = 16.7 ms incl. CPU).
    pub frame_budget_ms: f32,
    /// Lowest scale the adaptive resolution may pick.
    pub min_render_scale: f32,
    /// Automatic frame pacing (`crate::pacing`): draws on every refresh when the GPU keeps up, on every
    /// 2nd, 3rd, ... when frames miss their slot, and back when there is headroom (`stats.render.pacing`).
    /// `max_fps` is only an upper limit on top. False = the cadence follows `max_fps` alone.
    pub auto_frame_cap: bool,
    /// Without GPU timestamps the latency path lowers `render_scale` before the automatic cadence would
    /// drop below this rate (default 30).
    pub pacing_min_fps: f32,
    /// Cadence floor for the automatic frame pacing (fps, default 0 = off): the controller never steps to a
    /// cadence slower than this rate (30 on 92 Hz = every 3rd refresh, 30.6 fps), even when windows measure
    /// a slower GPU frame: late frames then slip a refresh (back-pressure) instead of the whole cadence
    /// dropping to 15-18 fps. For games that prefer "30 with an occasional late frame" over a steady 15.
    pub pacing_hold_fps: f32,
    /// Test switch: extra GPU work per frame in ms (a compute pass, calibrated with timestamps when the
    /// device has them; page URL `?gpu_slow=N`). 0 = off.
    pub gpu_slow_ms: f32,
    /// Multiplies every LOD switch distance: **bigger = more detail** (2 = full detail twice as far,
    /// 0.5 = switch to coarser levels / impostors at half the distance; phones want < 1, a far
    /// top-down camera over small models > 1). Never changes itself: set it per game / quality
    /// profile. API name also accepted as `lod_bias` (its old name).
    pub lod_distance_scale: f32,
    /// Far clip for drawn geometry in metres (0 = off): entities whose bounds are farther from the
    /// camera are not drawn (main view; shadows unaffected), and every surface fades into the fog /
    /// horizon colour over the last `view_fade` fraction of it, so raising it shows no hard edge.
    pub view_distance: f32,
    /// Fraction of `view_distance` used for the fade into the fog (default 0.2).
    pub view_fade: f32,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            sun_dir: Vec3::new(-0.4, -1.0, -0.3),
            sun_color: Vec3::new(1.0, 0.96, 0.9),
            sun_intensity: 3.2,
            sky_color: Vec3::new(0.30, 0.38, 0.52),
            ground_color: Vec3::new(0.12, 0.10, 0.09),
            clear_color: Vec3::new(0.30, 0.42, 0.60),
            shadows: true,
            shadow_mode: ShadowMode::Realtime,
            shadow_bake_margin: default_bake_margin(),
            shadow_bake_taps: default_bake_taps(),
            blob_opacity: default_blob_opacity(),
            shadow_map_size: default_shadow_map_size(),
            shadow_distance: 160.0,
            shadow_cascades: 4,
            shadow_split_lambda: 0.8,
            shadow_step_deg: 0.5,
            shadow_fade_ms: 400.0,
            shadow_cache: true,
            shadow_static_cache: true,
            shadow_dither: false,
            depth_prepass: true,
            shadow_refresh: [2, 3, 4],
            shadow_margin: 0.08,
            light_cluster_far: 400.0,
            gpu_culling: true,
            occlusion_culling: true,
            occlusion_min_triangles: 100_000,
            occlusion_min_ratio: 0.08,
            max_frames_in_flight: 2,
            max_fps: 0.0,
            solid_fade: false,
            camera_jitter: Vec3::ZERO,
            freeze_time: false,
            depth_jitter: 0.0,
            reverse_draw_order: false,
            debug_view: 0,
            anisotropy: 8,
            pbr_lean: false,
            pbr_auto_lean: true,
            pbr_lean_lights: true,
            sky: true,
            sky_zenith: Vec3::new(0.16, 0.30, 0.62),
            sky_horizon: Vec3::new(0.60, 0.72, 0.86),
            sun_size_deg: 1.2,
            fog_density: 0.012,
            fog_height_falloff: 0.08,
            fog_start: 15.0,
            fog_max: 0.9,
            fog_color: None,
            sky_mode: 0,
            atmosphere_intensity: 12.0,
            clouds: 0.0,
            cloud_speed: 1.0,
            stars: 1.0,
            time_of_day: 14.0,
            day_cycle: false,
            day_length_minutes: 0.0,
            sun_azimuth_deg: 20.0,
            sun_max_elevation_deg: 60.0,
            daylight_intensity: 3.2,
            sun_scale: 1.0,
            ambient_scale: 1.0,
            ambient_specular: 0.0,
            shade_skip: 0,
            stud_relief: 2,
            moon_intensity: 1.0,
            day_cycle_exposure: true,
            lens_flare: 1.0,
            skybox_blend: 1.0,
            skybox_night_blend: 1.0,
            skybox_rotation_deg: 0.0,
            skybox_intensity: 1.0,
            water_ssr: true,
            water_refraction: 1.0,
            water_caustics: 1.0,
            exposure: 1.0,
            bloom: true,
            fxaa: true,
            direct_output: true,
            bloom_intensity: 0.35,
            bloom_threshold: 1.2,
            bloom_knee: 0.6,
            bloom_radius: 0.8,
            depth_darkening: 1.0,
            depth_darkening_radius: 30.0,
            depth_darkening_range: 1.5,
            vignette: 0.15,
            vignette_color: [0.0; 3],
            vignette_radius: 0.0,
            vignette_softness: 0.5,
            vignette_roundness: 1.0,
            saturation: 1.05,
            grade: crate::post::Grade::default(),
            grain: 0.0,
            grain_size: 1.0,
            particles: true,
            grass: true,
            render_scale: 1.0,
            auto_resolution: true,
            frame_budget_ms: 11.0,
            min_render_scale: 0.5,
            auto_frame_cap: true,
            pacing_min_fps: 30.0,
            pacing_hold_fps: 0.0,
            gpu_slow_ms: 0.0,
            lod_distance_scale: 1.0,
            view_distance: 0.0,
            view_fade: 0.2,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct FrameStats {
    /// Shadow stability: checksum of the current cascade matrices (constant while camera and
    /// shadow direction are still: no texel-grid shift), shadow-direction steps so far, and the
    /// weight of the previous direction while cross-fading (0 = not fading).
    pub shadow_hash: f64,
    pub shadow_steps: u32,
    pub shadow_fade: f32,
    /// Cascades of the current set not yet re-rendered after a sun step (they still hold an
    /// older direction): their pixels use the previous set. Bit k = cascade k.
    pub shadow_stale: u32,
    pub draw_calls: u32,
    pub shadow_draw_calls: u32,
    /// Blob shadows drawn this frame (`BlobShadow`, baked / blob shadow modes).
    pub blob_shadows: u32,
    pub shadow_mode: ShadowMode,
    /// Shadow passes rendered this frame (the others reused their cached map).
    pub shadow_passes_rendered: u32,
    pub shadow_passes_cached: u32,
    /// Static shadow copies re-rendered this frame (the other split passes only drew the dynamic casters).
    pub shadow_static_rendered: u32,
    /// Shadow-map texels restored from the static copies this frame (dirty rects of moving casters).
    pub shadow_restored_texels: u32,
    /// Why static copies were re-rendered (totals): [no copy yet, sun direction, static caster
    /// changed, cascade re-fitted (camera left the margin), copy not kept].
    pub shadow_static_why: [u32; 5],
    /// Draws of faded entities through the solid-fade path this frame (`settings.solid_fade`).
    pub solid_fade_draws: u32,
    /// Frame pacing: cadence, back-pressure, latency, misses (`crate::pacing`).
    pub pacing: crate::pacing::PacingStats,
    /// Per cascade of the current set: re-rendered this frame (false = cached map reused).
    pub shadow_cascades_rendered: Vec<bool>,
    /// Hi-Z occlusion culling ran this frame (off: too little geometry, or auto off).
    pub hiz_active: bool,
    /// The main view went straight into the canvas (LDR pipelines, no composite pass).
    pub direct_output: bool,
    /// Why not (empty when active): "not built" (RenderConfig), "off", "bloom", "fxaa", ...
    pub direct_blocked: &'static str,
    /// The lean built-in set: "" (not built), "compiling: <spec>" or "ready: <spec>" (what it is
    /// specialised for: shadow path, clustered lights, ambient specular).
    pub lean: String,
    /// Instance record slots in use (stable per entity).
    pub instance_slots: u32,
    /// Instance records + id lists uploaded this frame (only what changed), bytes.
    pub instance_upload_bytes: u64,
    pub visible: u32,
    pub culled: u32,
    /// Triangles drawn in the main view this frame (GPU path: after frustum/Hi-Z culling and LOD, from
    /// the async readback, plus the CPU-drawn blended geometry).
    pub triangles: u64,
    /// LOD-0 triangles of every main-view candidate (all objects on the camera's layers, before culling):
    /// the work the cull pass starts from; decides whether Hi-Z runs.
    pub candidate_triangles: u64,
    /// Instances with a `Lod` component drawn at level 0, 1, 2, 3+.
    pub lod_levels: [u32; 4],
    /// Alpha-blended instances drawn this frame (sorted back to front) and their draw calls.
    pub transparent: u32,
    pub transparent_draw_calls: u32,
    /// GPU milliseconds per pass from timestamp queries (None: unsupported). Async, 1–3 frames old.
    pub gpu_ms: Option<crate::gpu_timing::GpuTimes>,
    /// True when this frame was culled on the GPU. Then `visible` = candidates sent to the GPU and
    /// the gpu_* counters below come from an async readback (1-3 frames old).
    pub gpu_culling: bool,
    pub gpu_frustum_culled: u32,
    pub gpu_occluded: u32,
    pub gpu_visible: u32,
    /// Triangles the GPU path actually drew in the main view / all shadow passes (after culling and
    /// LOD; async readback). `candidate_triangles` is the LOD-0 upper bound before culling.
    pub gpu_triangles: u32,
    pub gpu_shadow_triangles: u32,
    pub width: u32,
    pub height: u32,
    /// Canvas size; `width`/`height` are the (possibly scaled) scene resolution.
    pub canvas: [u32; 2],
    pub render_scale: f32,
    /// Live particles drawn this frame.
    pub particles: u32,
    /// GPU frames that took > 1.4x the typical frame and longer than the slot (each logged as
    /// `gpu spike: ..` with what the frame contained, at most every 2 s).
    pub gpu_spikes: u32,
    /// Grass blade instances drawn (upper bound; the vertex shader drops empty cells).
    pub grass_blades: u32,
    /// Clustered lighting (total lights, visible, max per cluster, index count, CPU ms).
    pub lights: crate::lights::LightStats,
    /// Far distance of each shadow cascade (m).
    pub cascades: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Builtins {
    pub cube: MeshId,
    pub sphere: MeshId,
    pub plane: MeshId,
    /// 1x1 quad in the XY plane facing +Z, UV (0,0) top-left (world panels, billboards).
    pub quad: MeshId,
    /// LOD chain for `sphere` (32x16 -> 16x8 -> 8x6 segments).
    pub sphere_lod: Lod,
    pub default_material: MaterialId,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    cascades: [[[f32; 4]; 4]; MAX_CASCADES],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    sky_color: [f32; 4],
    ground_color: [f32; 4],
    counts: [u32; 4],
    time: [f32; 4],
    inv_view_proj: [[f32; 4]; 4],
    fog: [f32; 4],
    fog_color: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    view: [[f32; 4]; 4],
    cascade_splits: [f32; 4],
    cascade_texel: [f32; 4],
    cluster: [f32; 4],
    screen: [f32; 4],
    sky_sun: [f32; 4],
    sky_sun_color: [f32; 4],
    sky_moon: [f32; 4],
    sky_params: [f32; 4],
    skybox: [f32; 4],
    misc: [f32; 4],
    scene_min: [f32; 4],
    scene_max: [f32; 4],
    cascades_prev: [[[f32; 4]; 4]; MAX_CASCADES],
    /// x = first layer of the current cascade set, y = of the previous set, z = weight of the
    /// previous set (cross-fade, 0 = none)
    shadow_sets: [f32; 4],
    /// View depth of a world position: `dot(view_z.xyz, p) + view_z.w` (row 2 of the view matrix, negated).
    view_z: [f32; 4],
    /// Cascade transition bands: `t_k = clamp(vz * a[k] + b[k])` runs 0..1 over the last 15% of
    /// cascade k (k < count - 1; 0 for the others), so their sum is cascade index + blend weight.
    shadow_band_a: [f32; 4],
    shadow_band_b: [f32; 4],
    /// x = 1 / shadow-map size, y = size - 0.5 (largest valid texel coordinate), zw = fade to lit over
    /// the last 15% of the last cascade (`vz * z + w`)
    shadow_params: [f32; 4],
    /// x = 1: dithered cascade transition (`RenderSettings::shadow_dither`)
    shadow_opts: [f32; 4],
    /// Shadow lookup rows per (set, cascade): index = cascade + 4 * (previous set). Texel coordinate
    /// (minus 0.5) = `dot(shadow_u/v[i], (p, 1))`, compare depth (bias included) = `dot(shadow_w[i], (p, 1))`
    /// with p = world + normal * shadow_k[i].x; shadow_k[i].y = array layer. A stale current-set cascade
    /// (sun step) holds the previous set's rows.
    shadow_u: [[f32; 4]; MAX_CASCADES * 2],
    shadow_v: [[f32; 4]; MAX_CASCADES * 2],
    shadow_w: [[f32; 4]; MAX_CASCADES * 2],
    shadow_k: [[f32; 4]; MAX_CASCADES * 2],
    pushers: [[f32; 4]; MAX_PUSHERS],
    push: [f32; 4],
    /// Direct output: exposure (incl. day/night), saturation, vignette.
    ldr: [f32; 4],
    /// Blob shadows (`BlobShadow`), two vec4 each: (foot centre, radius), (opacity, reach below, height, 0); decals in the blend pass.
    blobs: [[f32; 4]; MAX_BLOBS * 2],
}

/// Pushers per frame (`Renderer::set_pushers`).
pub const MAX_PUSHERS: usize = 16;
/// Blob shadows drawn per frame (the ones nearest to the camera).
pub const MAX_BLOBS: usize = 16;

/// Sky resources shared by every view: the atmosphere LUT (rendered per view), its sampler, the
/// skybox image (1x1 dummy until `set_skybox`) and the LUT pipeline.
struct SkyGpu {
    lut_view: GpuTextureView,
    sampler: GpuSampler,
    skybox_view: GpuTextureView,
    pipeline: GpuRenderPipeline,
    group: GpuBindGroup,
}

const SKY_LUT_SIZE: (u32, u32) = (192, 108);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceRaw {
    model: [[f32; 4]; 4],
    normal: [[f32; 4]; 4],
    base_color: [f32; 4],
    emissive_metallic: [f32; 4],
    params: [f32; 4],
    maps: [f32; 4],
    /// Material::studs: x = studs per UV unit (0 = off), y = height, z = base radius, w = top radius
    studs: [f32; 4],
    /// x = bevel, y = strength, z = 1: only faces whose normal points up, w = unused
    studs2: [f32; 4],
    /// Material::triplanar: x = metres per tile (0 = mesh UVs), y = blend sharpness;
    /// Material::parallax_fade: z = start, w = end distance (0 = no fade)
    tri: [f32; 4],
}

#[derive(Clone, Debug, Serialize)]
pub struct TexInfo {
    #[serde(skip)]
    pub(crate) tex: Option<GpuTexture>,
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub uploads: u32,
    /// Linear (data) texture: normal / height maps. Colour textures are sRGB.
    pub linear: bool,
}

/// Distance-based level of detail. `meshes[0]` is used up to `distances[0]` (camera distance
/// divided by the entity's largest scale axis, i.e. in mesh-local units), `meshes[i]` up to `distances[i]`; beyond the last distance the last mesh is used
/// (or the instance is skipped when `cull_beyond` is set). See [`Renderer::add_mesh_with_lods`].
#[derive(Clone, Debug, Serialize)]
pub struct Lod {
    pub meshes: Vec<MeshId>,
    pub distances: Vec<f32>,
    pub cull_beyond: bool,
}

impl Lod {
    pub fn pick(&self, dist: f32) -> Option<(usize, MeshId)> {
        for (i, d) in self.distances.iter().enumerate() {
            if dist <= *d {
                return self.meshes.get(i).map(|m| (i, *m));
            }
        }
        if self.cull_beyond {
            None
        } else {
            self.meshes.last().map(|m| (self.meshes.len() - 1, *m))
        }
    }
}

/// CPU copy of a mesh: positions and triangle indices.
pub type CpuMesh = (Vec<[f32; 3]>, Vec<u32>);

pub struct GpuMesh {
    pub name: String,
    pub(crate) vb: GpuBuffer,
    pub(crate) ib: GpuBuffer,
    pub index_count: u32,
    pub vertex_count: u32,
    pub bounds_center: Vec3,
    pub bounds_radius: f32,
    /// CPU copy (positions, indices) for analysis tools such as the z-fighting check; kept for
    /// meshes up to 60k indices.
    pub cpu: Option<std::rc::Rc<CpuMesh>>,
    /// Full CPU copy (positions, normals, UVs) for static batching; same size limit as `cpu`.
    pub data: Option<std::rc::Rc<MeshData>>,
    /// Bumped by every vertex update (skinning, morphs): the shadow cache sees deformed meshes.
    pub version: u32,
}

/// What building a PBR pipeline set needs besides the module: at startup for pbr.wgsl, later for
/// every surface shader (`Renderer::add_surface_shader`).
#[derive(Clone)]
struct PbrBuild {
    layout: GpuPipelineLayout,
    layout_t: GpuPipelineLayout,
    samples: u32,
    direct_fail: String,
    /// Override constants of the lean set (`LeanSpec`), used for pipelines labelled "pbr-lean".
    lean: LeanSpec,
}

/// What the lean set is specialised for (pbr.wgsl overrides `SHADOW_PATH`, `LIGHTS`, `AMBIENT_SPEC`):
/// taken from the settings each frame; a change rebuilds the set.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct LeanSpec {
    /// 0 = runtime choice, 1 = cascades, 2 = baked single tap, 3 = no shadow map
    shadow_path: u8,
    lights: bool,
    ambient_spec: bool,
}

impl LeanSpec {
    fn from_settings(s: &RenderSettings) -> Self {
        let shadow_path = if !(s.shadows && s.shadow_mode != ShadowMode::Blob) {
            3
        } else if s.shadow_mode == ShadowMode::Baked && s.shadow_bake_taps < 4 {
            2
        } else {
            1
        };
        LeanSpec { shadow_path, lights: s.pbr_lean_lights, ambient_spec: s.ambient_specular > 0.0 }
    }

    fn describe(&self) -> String {
        let sh = ["runtime", "cascades", "baked", "none"][self.shadow_path as usize];
        format!("shadows {sh}, lights {}, ambient specular {}", if self.lights { "on" } else { "off" }, if self.ambient_spec { "on" } else { "off" })
    }
}

fn pbr_vertex_layout() -> GpuVertexBufferLayout {
    let attrs = [
        GpuVertexAttribute::new(GpuVertexFormat::Float32x3, 0, 0),
        GpuVertexAttribute::new(GpuVertexFormat::Float32x3, 12, 1),
        GpuVertexAttribute::new(GpuVertexFormat::Float32x2, 24, 2),
        GpuVertexAttribute::new(GpuVertexFormat::Unorm8x4, 32, 3),
    ];
    GpuVertexBufferLayout::new(std::mem::size_of::<Vertex>() as u32, &attrs)
}

/// One variant of a PBR pipeline set (see `PbrSet`). kind 0 = opaque (no discard -> early-Z), 1 = alpha-test / UI,
/// 2 = blend. variant: 0 = normal, 1 = depth prepass (depth only), 2 = after a prepass (depth equal, no write),
/// 3 = blended with depth equal (solid fade colour), 4 = depth only without colour target (solid fade depth).
/// ldr: Some(canvas view format) = direct-output variant (tonemaps in the shader; optional, its failures go to
/// `ldr_check`). `name`: label prefix ("pbr", or "surf-<name>").
#[allow(clippy::too_many_arguments)]
fn make_pbr_pipeline(device: &GpuDevice, b: &PbrBuild, module: &GpuShaderModule, name: &str, kind: u8, two_sided: bool, variant: u8, ldr: Option<GpuTextureFormat>, ldr_check: &Rc<crate::debug::PipelineSet>) -> Result<(GpuRenderPipeline, Rc<Cell<bool>>), String> {
        let (desc, label) = pbr_pipeline_desc(b, module, name, kind, two_sided, variant, ldr);
        let label = label.as_str();
        if ldr.is_some() {
            let p = crate::debug::create_pipeline_optional(device, &desc, label, ldr_check, DIRECT_FALLBACK)?;
            return Ok((p, Rc::new(Cell::new(false))));
        }
        crate::debug::create_pipeline_guarded(device, &desc, label)
}

/// The variants of a `PbrSet` in slot order: (kind, two_sided, variant); 0..6 = main, 6..10 = prepass, 10..14 = fade.
const PBR_SLOTS: [(u8, bool, u8); 14] = [
    (0, false, 0), (0, true, 0), (1, false, 0), (1, true, 0), (2, false, 0), (2, true, 0),
    (0, false, 1), (0, true, 1), (0, false, 2), (0, true, 2),
    (0, false, 4), (0, true, 4), (2, false, 3), (2, true, 3),
];

/// Descriptor + label of one PBR pipeline variant (see `make_pbr_pipeline`).
fn pbr_pipeline_desc(b: &PbrBuild, module: &GpuShaderModule, name: &str, kind: u8, two_sided: bool, variant: u8, ldr: Option<GpuTextureFormat>) -> (GpuRenderPipelineDescriptor, String) {
        let blend = kind == 2;
        let vs = GpuVertexState::new(module);
        vs.set_entry_point("vs_main");
        vs.set_buffers(&[JsNullable::wrap(pbr_vertex_layout())]);
        let target = GpuColorTargetState::new(ldr.unwrap_or(crate::post::HDR_FORMAT));
        if blend {
            let c = GpuBlendComponent::new();
            c.set_src_factor(GpuBlendFactor::SrcAlpha);
            c.set_dst_factor(GpuBlendFactor::OneMinusSrcAlpha);
            c.set_operation(GpuBlendOperation::Add);
            let a = GpuBlendComponent::new();
            a.set_src_factor(GpuBlendFactor::One);
            a.set_dst_factor(GpuBlendFactor::OneMinusSrcAlpha);
            a.set_operation(GpuBlendOperation::Add);
            target.set_blend(&GpuBlendState::new(&a, &c));
        }
        if variant == 1 {
            target.set_write_mask(0);
        }
        let fs = GpuFragmentState::new(module, &[JsNullable::wrap(target)]);
        fs.set_entry_point(if blend { "fs_blend" } else if variant == 1 { "fs_depth" } else { "fs_main" });
        let consts = js_sys::Object::new();
        let _ = js_sys::Reflect::set(&consts, &"ALPHA_TEST".into(), &(if kind == 0 { 0.0 } else { 1.0 }).into());
        if ldr.is_some() {
            let _ = js_sys::Reflect::set(&consts, &"LDR_OUT".into(), &1.0.into());
        }
        if name == "pbr-lean" {
            let _ = js_sys::Reflect::set(&consts, &"LEAN".into(), &1.0.into());
            let _ = js_sys::Reflect::set(&consts, &"SHADOW_PATH".into(), &(b.lean.shadow_path as f64).into());
            let _ = js_sys::Reflect::set(&consts, &"LIGHTS".into(), &(b.lean.lights as u32 as f64).into());
            let _ = js_sys::Reflect::set(&consts, &"AMBIENT_SPEC".into(), &(b.lean.ambient_spec as u32 as f64).into());
        }
        fs.set_constants(consts.unchecked_ref());
        let prim = GpuPrimitiveState::new();
        prim.set_topology(GpuPrimitiveTopology::TriangleList);
        prim.set_cull_mode(if two_sided { GpuCullMode::None } else { GpuCullMode::Back });
        prim.set_front_face(GpuFrontFace::Ccw);
        let ds = GpuDepthStencilState::new(DEPTH_FORMAT);
        ds.set_depth_write_enabled(!blend && variant != 2); // blended surfaces test but do not write depth
        // after the prepass the depth buffer already holds the nearest surface: only it is shaded
        ds.set_depth_compare(if variant == 2 || variant == 3 { GpuCompareFunction::Equal } else { GpuCompareFunction::Less });
        let ms = GpuMultisampleState::new();
        ms.set_count(b.samples);
        let desc = GpuRenderPipelineDescriptor::new(if blend { &b.layout_t } else { &b.layout }, &vs);
        let label = match (kind, two_sided) {
            (0, false) => "pbr-opaque",
            (0, true) => "pbr-opaque-2s",
            (1, false) => "pbr-mask",
            (1, true) => "pbr-mask-2s",
            (_, false) => "pbr-blend",
            (_, true) => "pbr-blend-2s",
        };
        let label = match variant {
            1 => if two_sided { "pbr-prepass-2s" } else { "pbr-prepass" },
            2 => if two_sided { "pbr-opaque-eq-2s" } else { "pbr-opaque-eq" },
            3 => if two_sided { "pbr-fade-2s" } else { "pbr-fade" },
            4 => if two_sided { "pbr-fade-depth-2s" } else { "pbr-fade-depth" },
            _ => label,
        };
        let label = if ldr.is_some() { format!("{label}-ldr") } else { label.to_string() };
        // surface-shader sets: "surf-<name>-opaque", ..
        let label = if name == "pbr" { label } else { label.replacen("pbr", name, 1) };
        desc.set_label(&label);
        if variant != 4 {
            desc.set_fragment(&fs);
        }
        desc.set_primitive(&prim);
        desc.set_depth_stencil(&ds);
        desc.set_multisample(&ms);
        if ldr.is_some() && ((b.direct_fail == "1" && label == "pbr-opaque-eq-2s-ldr") || (b.direct_fail == "2" && label == "pbr-opaque-ldr")) {
            ms.set_count(3); // invalid sample count: a validation error, like a driver failure
        }
        (desc, label)
}

pub struct Renderer {
    pub device: GpuDevice,
    pub queue: GpuQueue,
    context: GpuCanvasContext,
    /// [opaque, opaque 2-sided, alpha-test, alpha-test 2-sided, blended, blended 2-sided].
    /// Opaque pipelines are compiled without `discard` (early-Z).
    pipelines: [GpuRenderPipeline; 6],
    /// Depth prepass: [prepass, prepass 2-sided, opaque after prepass (depth equal), 2-sided].
    prepass_pipelines: [GpuRenderPipeline; 4],
    prepass_broken: [Rc<Cell<bool>>; 4],
    /// Solid fade: [depth only, 2-sided, blended depth-equal, 2-sided] (`settings.solid_fade`).
    fade_pipelines: [GpuRenderPipeline; 4],
    fade_broken: [Rc<Cell<bool>>; 4],
    /// Game surface shaders (`add_surface_shader`); index = `SurfaceShaderId`
    pub(crate) surfaces: Vec<SurfaceShader>,
    surface_gen: u64,
    /// Asynchronous pipeline compiles (surface shaders) and their record (`pipelines` command).
    pub(crate) pipes: crate::pipelines::Compiler,
    /// Pipeline sets (bit = set index, 0 = built-in) whose draws were skipped this frame because a
    /// pipeline was not ready / broken: a set still compiling is reported as "late pipeline".
    skipped_sets: Cell<u64>,
    /// Page URL `?render=..`: settings forced every frame (`app`).
    pub(crate) url_render: Option<serde_json::Map<String, serde_json::Value>>,
    /// Anisotropy the colour sampler was created with.
    aniso_current: u32,
    /// `settings.pbr_lean`: the lean built-in set (async; `lean_pending` pipelines outstanding, failed
    /// slot bits).
    lean_set: Option<PbrSet>,
    lean_pending: u8,
    lean_failed: u16,
    /// Generation of the lean set (`PipeKey::gen`): results of an older, rebuilt set are dropped.
    lean_gen: u64,
    /// pbr.wgsl as compiled (common.wgsl prepended, MSAA substitution): the source surface shaders patch
    pbr_src: String,
    pbr_build: PbrBuild,
    /// Prewarm on the next main-view frame (`prewarm()`; once automatically at startup): every
    /// pipeline variant a game reaches later (mask, blend, solid fade, depth-equal) draws one triangle
    /// into a 1x1 scissor, so mobile drivers that compile on first draw do it now, not mid-game.
    prewarm_pending: bool,
    prewarmed: bool,
    /// (solid_fade, day_cycle) last frame: switching one on prewarms again.
    warm_flags: (bool, bool),
    /// First real use of a lazily reached path (bit per kind), logged with the next frame's interval.
    first_use_seen: u32,
    first_use_log: Vec<&'static str>,
    first_use_frame: u64,
    render_frames: u64,
    /// Set when the driver failed to build that pipeline: its draws are skipped (see
    /// `debug::create_pipeline_guarded`), so one broken shader does not blank the whole frame.
    pipeline_broken: [Rc<Cell<bool>>; 6],
    shadow_pipeline: GpuRenderPipeline,
    shadow_mask_pipeline: GpuRenderPipeline,
    bgl0: GpuBindGroupLayout,
    bgl0_shadow: GpuBindGroupLayout,
    bgl1: GpuBindGroupLayout,
    /// Material group: base colour, sampler, normal map, height map.
    bgl_mat: GpuBindGroupLayout,
    /// Group 0 for the blend pass: bgl0 + the opaque scene depth (binding 5).
    bgl0_t: GpuBindGroupLayout,
    bind0_t: Option<GpuBindGroup>,
    sky_gpu: SkyGpu,
    /// Inputs of the last sky-LUT render (sun, moon, intensities); the LUT is only redrawn when they change.
    sky_lut_key: [f32; 10],
    /// Instance records at stable slots (what `instance_buf` holds).
    pool: InstancePool,
    /// GPU-driven scene of the main view (persistent objects + draw groups), see `gpu_scene.rs`.
    scene: gpu_scene::GpuScene,
    scene_gpu: Option<gpu_scene::SceneGpu>,
    /// Content version per material: bumped when a material handed out by `material_mut` really
    /// differs from its snapshot (the scene rebuilds entities whose material changed; code that
    /// writes the same values every frame costs nothing).
    material_ver: Vec<u32>,
    material_snap: Vec<Material>,
    material_touched: Vec<u32>,
    /// Bumped when `visible_buf` is recreated (bind groups that write it go stale).
    ids_gen: u32,
    /// What `visible_buf` holds (diff upload; u32::MAX where the GPU cull wrote).
    ids_uploaded: Vec<u32>,
    /// Per-frame scratch for the id list.
    scratch_ids: Vec<u32>,
    skybox: Option<TextureId>,
    /// Derived sky / day-night state (sun, moon, daylight, night), see `crate::sky`.
    pub sky: crate::sky::SkyState,
    globals_buf: GpuBuffer,
    instance_buf: GpuBuffer,
    /// Instance indices drawn by the main pass (identity on CPU path, written by cull.wgsl on GPU path).
    visible_buf: GpuBuffer,
    cull: Option<crate::gpu_cull::GpuCull>,
    /// GPU pass timing (timestamp queries), None when the adapter lacks `timestamp-query`.
    timing: Option<crate::gpu_timing::GpuTiming>,
    pub gpu_culling_supported: bool,
    instance_cap: u32,
    ids_cap: u32,
    bind0: GpuBindGroup,
    /// One shadow bind group per cascade (its light matrix at a different uniform offset).
    bind0_shadow: Vec<GpuBindGroup>,
    /// Shadow map array (sampling view) + one attachment view per cascade layer.
    shadow_view: GpuTextureView,
    shadow_layers: Vec<GpuTextureView>,
    /// Static shadow cache: per layer a depth texture with only the static casters and a bind
    /// group to read it (lazy).
    static_shadow: Vec<Option<(GpuTextureView, GpuBindGroup)>>,
    /// Writes a rect of a static copy back into a shadow layer (fullscreen triangle, frag_depth).
    shadow_restore: (GpuRenderPipeline, GpuBindGroupLayout),
    shadow_size: u32,
    /// Shadow-map sets allocated (1, or 2 once a stepped sun cross-fades).
    shadow_sets: u32,
    /// Stepped shadow direction, the set it is rendered into, and the cross-fade from the previous
    /// direction (direction, start ms).
    shadow_dir: Option<Vec3>,
    shadow_cur_set: u32,
    shadow_fade: Option<(Vec3, f64)>,
    shadow_step_count: u32,
    /// `shadow_frame` of the last sun step: the new set's cascades k > 0 are rendered one per frame
    /// after it (spread over k frames instead of all at once).
    shadow_step_frame: u64,
    static_why: [u32; 5],
    /// Per shadow-map layer: what it currently holds (see `RenderSettings::shadow_cache`).
    shadow_cache: [ShadowLayer; 2 * MAX_CASCADES],
    shadow_frame: u64,
    /// Hi-Z auto off: main-view frame count, frames since it was (re)enabled, occluded and
    /// candidate sums of the current probe window, frame until which it stays off, off time of the
    /// next failed probe (frames: 5 s, doubled per failed probe up to 60 s, back to 5 s when one passes).
    hiz_auto: (u64, u32, u64, u64, u64, u64),
    cascade_buf: GpuBuffer,
    /// Clustered lighting buffers (lights, cluster grid, light index list).
    light_bufs: LightBufs,
    shadow_sampler: GpuSampler,
    pub(crate) color_sampler: GpuSampler,
    msaa_view: Option<GpuTextureView>,
    /// Samples per pixel of the scene targets (`RenderConfig::msaa`): 4, or 1 (FXAA).
    pub samples: u32,
    /// Direct output: LDR pipeline set + the sRGB canvas view format (`RenderConfig::direct_output`).
    ldr: Option<(ScenePipes, GpuTextureFormat)>,
    /// Driver status of every pipeline of the direct-output set: direct output runs only once all
    /// of them are known to build (`direct_blocked` "pipeline pending" / "pipeline").
    ldr_check: Rc<crate::debug::PipelineSet>,
    /// The direct-output set still waits for its prewarm draw (runs once `ldr_check` is healthy).
    ldr_warm_pending: bool,
    /// A failure of the set was written to localStorage (`DIRECT_FAIL_KEY`) / the GPU key it uses.
    ldr_fail_stored: bool,
    gpu_key: String,
    /// `?direct_fail=1` test run: that forced (late) failure is not remembered (`=2` is, like a real one).
    direct_fail_test: bool,
    /// `frame_probe` command: capture the next main-view frame (`crate::frame_probe`)
    pub(crate) frame_probe_armed: bool,
    /// instance slot whose record the probe echoes
    pub(crate) frame_probe_slot: u32,
    pub(crate) frame_probe_result: Rc<std::cell::RefCell<Option<serde_json::Value>>>,
    /// the canvas was configured with COPY_SRC (`?frame_probe=1`)
    pub(crate) frame_probe_canvas: bool,
    /// `?frame_probe=1`: main frames until the probe arms itself (once, ~3 s after the first frame)
    frame_probe_auto: u32,
    depth_view: Option<GpuTextureView>,
    /// Desktop GPU (AMD / NVIDIA / Intel: immediate-mode rendering) as opposed to a tile-based
    /// mobile GPU. Decides the load/store ops of the multisampled scene target: clears and discards
    /// are free on tilers, loads and stores are free on immediate-mode GPUs.
    pub immediate_gpu: bool,
    /// Post-processing, sky and particle pipelines.
    pub(crate) post: crate::post::Post,
    /// GPU grass on the terrain (settings: `renderer.grass.settings`).
    pub(crate) grass: crate::vegetation::GrassRenderer,
    /// HDR/bloom targets of the canvas.
    targets: Option<crate::post::PostTargets>,
    /// Render textures (rendered before the main view each frame they are due).
    pub(crate) rtts: Vec<crate::render_texture::RenderTexture>,
    /// Scene render size (canvas size x render_scale).
    size: (u32, u32),
    canvas_size: (u32, u32),
    adapt: (f32, f32, u32),
    adapt_last_change: f64,
    adapt_up_votes: u32,
    /// Windows in which the GPU timestamps claimed far more time than the frame interval allows.
    timing_strikes: u32,
    /// Frames actually rendered in the current adapt window (the frame limiter skips some).
    adapt_rendered: u32,
    /// Frame pacing: cadence, back-pressure, completion tracking.
    pub(crate) pacing: crate::pacing::FramePacing,
    /// `?gpu_timing=0`: timestamps are still measured (gpu_slow calibration) but hidden from stats and
    /// every decision, like on a device without them.
    timing_hidden: bool,
    /// The last `render` call drew the main view (false = skipped by back-pressure).
    last_drew: bool,
    /// GPU spike log: last timestamp sample seen, typical raw frame (slow average), last log time.
    spike_seen: u32,
    spike_avg: f32,
    spike_logged: f64,
    spike_count: u32,
    /// gpu_slow test pass: (pipeline, bind group, params buffer, iterations).
    slow: Option<(GpuComputePipeline, GpuBindGroup, GpuBuffer, f32, u32)>,
    /// Smoothed rAF interval (ms), the yardstick for a GPU backlog.
    frame_interval_ms: f32,
    /// When frames started being skipped (a promise that never resolves must not stop rendering).
    skip_since: Option<f64>,
    /// `copyExternalImageToTexture` works on this device (PowerVR B-Series writes zeros); if not,
    /// `update_texture` decodes through a 2D canvas and uploads with `writeTexture`.
    external_copy_ok: bool,
    pub(crate) meshes: Vec<GpuMesh>,
    /// Slots of removed meshes, reused by `add_mesh` (streaming frees and re-creates chunks).
    free_meshes: Vec<u32>,
    pub(crate) materials: Vec<Material>,
    /// Index 0 = 1x1 white default texture.
    pub(crate) tex_views: Vec<GpuTextureView>,
    /// 1x1 flat normal (0.5, 0.5, 1) used when a material has no normal map.
    flat_normal: Option<GpuTextureView>,
    /// Material bind groups by (base, normal, height) internal texture index (u32::MAX = default).
    mat_groups: std::collections::HashMap<(u32, u32, u32), GpuBindGroup>,
    /// Seconds since start (water animation).
    start_ms: f64,
    frozen_time: Option<f32>,
    /// GPU texture objects parallel to `textures` (for updates + mip generation).
    pub(crate) tex_objects: Vec<TexInfo>,
    pub(crate) impostor_gpu: Option<crate::impostor::ImpostorGpu>,
    pub(crate) empty_mesh_id: Option<MeshId>,
    mip_pipeline: GpuRenderPipeline,
    mip_pipeline_linear: GpuRenderPipeline,
    mip_sampler: GpuSampler,
    pub settings: RenderSettings,
    pub stats: FrameStats,
    pub builtin: Builtins,
    /// Matrices of the last rendered frame (for picking / world labels).
    pub last_view_proj: Mat4,
    pushers: [[f32; 4]; MAX_PUSHERS],
    push_count: u32,
    shadow_mode_seen: (ShadowMode, bool),
}

pub(crate) fn js_err(e: JsValue) -> String {
    e.as_string()
        .or_else(|| js_sys::JSON::stringify(&e).ok().and_then(|s| s.as_string()))
        .unwrap_or_else(|| format!("{e:?}"))
}

pub(crate) fn nums(v: &[u32]) -> Vec<Number> {
    v.iter().map(|&x| Number::from(x)).collect()
}

impl Renderer {
    pub async fn new(canvas: &HtmlCanvasElement, config: RenderConfig) -> Result<Renderer, String> {
        let samples = if config.msaa <= 1 { 1 } else { 4 };
        let gpu: Gpu = window().ok_or("no window")?.navigator().gpu();
        if gpu.is_undefined() {
            return Err(
                "WebGPU is not available (navigator.gpu is undefined). Use a current Chrome."
                    .into(),
            );
        }
        let opts = GpuRequestAdapterOptions::new();
        opts.set_power_preference(GpuPowerPreference::HighPerformance);
        let adapter = gpu
            .request_adapter_with_options(&opts)
            .await
            .map_err(js_err)?
            .as_option()
            .ok_or("navigator.gpu.requestAdapter() returned null (no suitable GPU)")?;
        let vendor = js_sys::Reflect::get(adapter.as_ref(), &"info".into())
            .ok()
            .and_then(|i| js_sys::Reflect::get(&i, &"vendor".into()).ok())
            .and_then(|v| v.as_string())
            .unwrap_or_default()
            .to_lowercase();
        let immediate_gpu = matches!(vendor.as_str(), "amd" | "nvidia" | "intel");
        let gpu_cull_supported = adapter.features().has(crate::gpu_cull::FEATURE);
        // `?gpu_timing=0` in the page URL: behave like a device without timestamp queries (tests of the
        // latency fallback of auto_resolution)
        let no_timing = js_sys::Reflect::get(&js_sys::global(), &"location".into())
            .and_then(|l| js_sys::Reflect::get(&l, &"search".into()))
            .ok()
            .and_then(|q| q.as_string())
            .is_some_and(|q| q.contains("gpu_timing=0"));
        // `?direct_fail=1`: the direct-output pipeline "pbr-opaque-eq-2s-ldr" is built invalid, `=2`: the
        // canary "pbr-opaque-ldr" (tests of the fallback when a phone driver cannot build the set)
        let direct_fail = js_sys::Reflect::get(&js_sys::global(), &"location".into())
            .and_then(|l| js_sys::Reflect::get(&l, &"search".into()))
            .ok()
            .and_then(|q| q.as_string())
            .and_then(|q| q.split(['?', '&']).find_map(|kv| kv.strip_prefix("direct_fail=").map(str::to_string)))
            .unwrap_or_default();
        // `?gpu_slow=N`: N ms of extra GPU work per frame (pacing tests)
        let slow_url = js_sys::Reflect::get(&js_sys::global(), &"location".into())
            .and_then(|l| js_sys::Reflect::get(&l, &"search".into()))
            .ok()
            .and_then(|q| q.as_string())
            .and_then(|q| q.trim_start_matches('?').split('&').find_map(|kv| kv.strip_prefix("gpu_slow=")).and_then(|v| v.parse::<f32>().ok()))
            .unwrap_or(0.0);
        let timing_supported = adapter.features().has(crate::gpu_timing::FEATURE);
        let dd = GpuDeviceDescriptor::new();
        let mut features = vec![];
        if gpu_cull_supported {
            features.push(js_sys::JsString::from(crate::gpu_cull::FEATURE));
        }
        if timing_supported {
            features.push(js_sys::JsString::from(crate::gpu_timing::FEATURE));
        }
        dd.set_required_features(&features);
        let device: GpuDevice = adapter
            .request_device_with_descriptor(&dd)
            .await
            .map_err(js_err)?;
        let queue = device.queue();
        let external_copy_ok = match probe_external_copy(&device, &queue).await {
            Ok(true) => true,
            Ok(false) => {
                crate::log_warn!("copyExternalImageToTexture writes no data on this GPU: images are uploaded through a 2D canvas + writeTexture");
                false
            }
            Err(e) => {
                crate::log_warn!("image upload self-test failed ({e}): images are uploaded through a 2D canvas + writeTexture");
                false
            }
        };

        let context: GpuCanvasContext = canvas
            .get_context("webgpu")
            .map_err(js_err)?
            .ok_or("canvas.getContext('webgpu') returned null")?
            .unchecked_into();
        let format = gpu.get_preferred_canvas_format();
        // A direct-output set that failed on this GPU before (`DIRECT_FAIL_KEY`) is skipped, and the canvas
        // is then configured exactly as without direct output (no sRGB view format, nothing unused configured).
        let gpu_key = direct_gpu_key(&adapter);
        let remembered = samples == 1
            && config.direct_output
            && direct_fail.is_empty()
            && local_storage().and_then(|s| s.get_item(DIRECT_FAIL_KEY).ok().flatten()).is_some_and(|v| v == gpu_key);
        // PowerVR (adapter vendor "img-tec"): its driver fails the set or loses the device ~40 s after
        // building it (B-series, Chrome 158), so the set is never requested there. `?direct_powervr=1`
        // overrides it (driver tests).
        let powervr_skip = vendor == "img-tec"
            && samples == 1
            && config.direct_output
            && !remembered
            && !js_sys::Reflect::get(&js_sys::global(), &"location".into())
                .and_then(|l| js_sys::Reflect::get(&l, &"search".into()))
                .ok()
                .and_then(|q| q.as_string())
                .is_some_and(|q| q.contains("direct_powervr=1"));
        let cfg = GpuCanvasConfiguration::new(&device, format);
        cfg.set_alpha_mode(GpuCanvasAlphaMode::Opaque);
        // `?frame_probe=1`: the canvas can be copied from, so `frame_probe` reads its centre pixel too
        let probe_canvas = js_sys::Reflect::get(&js_sys::global(), &"location".into())
            .and_then(|l| js_sys::Reflect::get(&l, &"search".into()))
            .ok()
            .and_then(|q| q.as_string())
            .is_some_and(|q| q.contains("frame_probe=1"));
        if probe_canvas {
            cfg.set_usage(gpu_texture_usage::RENDER_ATTACHMENT | gpu_texture_usage::COPY_SRC);
        }
        // direct output draws through an sRGB view of the canvas (hardware encode, linear blending)
        let ldr_format = match format {
            _ if samples != 1 || !config.direct_output || remembered || powervr_skip => None,
            GpuTextureFormat::Bgra8unorm => Some(GpuTextureFormat::Bgra8unormSrgb),
            GpuTextureFormat::Rgba8unorm => Some(GpuTextureFormat::Rgba8unormSrgb),
            _ => None,
        };
        if let Some(f) = ldr_format {
            cfg.set_view_formats(&[JsValue::from(f).unchecked_into()]);
        }
        context.configure(&cfg).map_err(js_err)?;

        // --- Bind group layouts ---------------------------------------------------------
        let vf = gpu_shader_stage::VERTEX | gpu_shader_stage::FRAGMENT;
        let uniform_entry = |binding: u32, vis: u32| {
            let e = GpuBindGroupLayoutEntry::new(binding, vis);
            let b = GpuBufferBindingLayout::new();
            b.set_type(GpuBufferBindingType::Uniform);
            e.set_buffer(&b);
            e
        };
        let storage_entry = |binding: u32, vis: u32| {
            let e = GpuBindGroupLayoutEntry::new(binding, vis);
            let b = GpuBufferBindingLayout::new();
            b.set_type(GpuBufferBindingType::ReadOnlyStorage);
            e.set_buffer(&b);
            e
        };
        let shadow_tex_entry = GpuBindGroupLayoutEntry::new(2, gpu_shader_stage::FRAGMENT);
        let t = GpuTextureBindingLayout::new();
        t.set_sample_type(GpuTextureSampleType::Depth);
        t.set_view_dimension(GpuTextureViewDimension::N2dArray);
        shadow_tex_entry.set_texture(&t);
        let shadow_samp_entry = GpuBindGroupLayoutEntry::new(3, gpu_shader_stage::FRAGMENT);
        let s = GpuSamplerBindingLayout::new();
        s.set_type(GpuSamplerBindingType::Comparison);
        shadow_samp_entry.set_sampler(&s);
        // sky LUT (10), sky sampler (11), skybox (12); scene colour (9, blend pass only)
        let float_tex = |binding: u32| {
            let e = GpuBindGroupLayoutEntry::new(binding, gpu_shader_stage::FRAGMENT);
            let t = GpuTextureBindingLayout::new();
            t.set_sample_type(GpuTextureSampleType::Float);
            e.set_texture(&t);
            e
        };
        let sky_samp = || {
            let e = GpuBindGroupLayoutEntry::new(11, gpu_shader_stage::FRAGMENT);
            let s = GpuSamplerBindingLayout::new();
            s.set_type(GpuSamplerBindingType::Filtering);
            e.set_sampler(&s);
            e
        };

        let bgl0 = device
            .create_bind_group_layout(&GpuBindGroupLayoutDescriptor::new(&[
                uniform_entry(0, vf),
                storage_entry(1, vf),
                storage_entry(4, gpu_shader_stage::VERTEX),
                shadow_tex_entry,
                shadow_samp_entry,
                storage_entry(6, gpu_shader_stage::FRAGMENT),
                storage_entry(7, gpu_shader_stage::FRAGMENT),
                storage_entry(8, gpu_shader_stage::FRAGMENT),
                float_tex(10),
                sky_samp(),
                float_tex(12),
            ]))
            .map_err(js_err)?;
        let bgl0_shadow = device
            .create_bind_group_layout(&GpuBindGroupLayoutDescriptor::new(&[
                uniform_entry(0, gpu_shader_stage::VERTEX),
                storage_entry(1, gpu_shader_stage::VERTEX),
                uniform_entry(2, gpu_shader_stage::VERTEX),
                storage_entry(4, gpu_shader_stage::VERTEX),
            ]))
            .map_err(js_err)?;
        let tex_entry = GpuBindGroupLayoutEntry::new(0, gpu_shader_stage::FRAGMENT);
        let t = GpuTextureBindingLayout::new();
        t.set_sample_type(GpuTextureSampleType::Float);
        tex_entry.set_texture(&t);
        let samp_entry = GpuBindGroupLayoutEntry::new(1, gpu_shader_stage::FRAGMENT);
        let s = GpuSamplerBindingLayout::new();
        s.set_type(GpuSamplerBindingType::Filtering);
        samp_entry.set_sampler(&s);
        let bgl1 = device
            .create_bind_group_layout(&GpuBindGroupLayoutDescriptor::new(&[tex_entry, samp_entry]))
            .map_err(js_err)?;
        let mat_tex = |binding: u32, vis: u32| {
            let e = GpuBindGroupLayoutEntry::new(binding, vis);
            let t = GpuTextureBindingLayout::new();
            t.set_sample_type(GpuTextureSampleType::Float);
            e.set_texture(&t);
            e
        };
        let mat_samp = GpuBindGroupLayoutEntry::new(1, vf);
        let s = GpuSamplerBindingLayout::new();
        s.set_type(GpuSamplerBindingType::Filtering);
        mat_samp.set_sampler(&s);
        let bgl_mat = device
            .create_bind_group_layout(&GpuBindGroupLayoutDescriptor::new(&[
                mat_tex(0, vf),
                mat_samp,
                mat_tex(2, gpu_shader_stage::FRAGMENT),
                mat_tex(3, vf),
            ]))
            .map_err(js_err)?;
        let depth_entry = GpuBindGroupLayoutEntry::new(5, gpu_shader_stage::FRAGMENT);
        let dt = GpuTextureBindingLayout::new();
        dt.set_sample_type(GpuTextureSampleType::Depth);
        dt.set_multisampled(samples > 1);
        depth_entry.set_texture(&dt);
        let st2 = GpuBindGroupLayoutEntry::new(2, gpu_shader_stage::FRAGMENT);
        let t2 = GpuTextureBindingLayout::new();
        t2.set_sample_type(GpuTextureSampleType::Depth);
        t2.set_view_dimension(GpuTextureViewDimension::N2dArray);
        st2.set_texture(&t2);
        let ss2 = GpuBindGroupLayoutEntry::new(3, gpu_shader_stage::FRAGMENT);
        let s2 = GpuSamplerBindingLayout::new();
        s2.set_type(GpuSamplerBindingType::Comparison);
        ss2.set_sampler(&s2);
        let bgl0_t = device
            .create_bind_group_layout(&GpuBindGroupLayoutDescriptor::new(&[
                uniform_entry(0, vf),
                storage_entry(1, vf),
                storage_entry(4, gpu_shader_stage::VERTEX),
                st2,
                ss2,
                depth_entry,
                storage_entry(6, gpu_shader_stage::FRAGMENT),
                storage_entry(7, gpu_shader_stage::FRAGMENT),
                storage_entry(8, gpu_shader_stage::FRAGMENT),
                float_tex(9),
                float_tex(10),
                sky_samp(),
                float_tex(12),
            ]))
            .map_err(js_err)?;

        // --- Shaders & pipelines ----------------------------------------------------------
        let common = include_str!("shaders/common.wgsl");
        let pbr_src = ms_src(&format!("{common}\n{}", include_str!("shaders/pbr.wgsl")), samples);
        let shadow_src = format!("{common}\n{}", include_str!("shaders/shadow.wgsl"));
        let pbr_module = device.create_shader_module(&GpuShaderModuleDescriptor::new(&pbr_src));
        pbr_module.set_label("pbr.wgsl");
        let shadow_module =
            device.create_shader_module(&GpuShaderModuleDescriptor::new(&shadow_src));
        shadow_module.set_label("shadow.wgsl");
        crate::debug::report_shader_errors(&pbr_module, "pbr.wgsl");
        crate::debug::report_shader_errors(&shadow_module, "shadow.wgsl");

        let vertex_layout = || {
            let attrs = [
                GpuVertexAttribute::new(GpuVertexFormat::Float32x3, 0, 0),
                GpuVertexAttribute::new(GpuVertexFormat::Float32x3, 12, 1),
                GpuVertexAttribute::new(GpuVertexFormat::Float32x2, 24, 2),
                GpuVertexAttribute::new(GpuVertexFormat::Unorm8x4, 32, 3),
            ];
            GpuVertexBufferLayout::new(std::mem::size_of::<Vertex>() as u32, &attrs)
        };

        let layout = device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[
            JsNullable::wrap(bgl0.clone()),
            JsNullable::wrap(bgl_mat.clone()),
        ]));
        let layout_t = device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[
            JsNullable::wrap(bgl0_t.clone()),
            JsNullable::wrap(bgl_mat.clone()),
        ]));
        // Main pipelines: (kind, double_sided) variants of the same PBR shader.
        // kind 0 = opaque (no discard -> early-Z), 1 = alpha-test / UI, 2 = blend.
        // variant: 0 = normal, 1 = depth prepass (depth only), 2 = after a prepass (depth equal, no write),
        // 3 = blended with depth equal (solid fade colour), 4 = depth only without colour target (solid fade depth)
        // ldr: Some(canvas view format) = direct-output variant (tonemaps in the shader)
        // the direct-output set is optional: a driver failure falls back to the composite path
        let ldr_check = Rc::new(crate::debug::PipelineSet::default());
        let pbr_build = PbrBuild { layout: layout.clone(), layout_t: layout_t.clone(), samples, direct_fail: direct_fail.clone(), lean: LeanSpec::default() };
        let make_pipeline_f = |kind: u8, two_sided: bool, variant: u8, ldr: Option<GpuTextureFormat>| make_pbr_pipeline(&device, &pbr_build, &pbr_module, "pbr", kind, two_sided, variant, ldr, &ldr_check);
        let make_pipeline_v = |kind: u8, two_sided: bool, variant: u8| make_pipeline_f(kind, two_sided, variant, None);
        let make_pipeline = |kind: u8, two_sided: bool| make_pipeline_v(kind, two_sided, 0);
        // direct output: the same variants into the sRGB canvas view (sky + particles come from Post)
        // A driver that cannot build one of the set usually builds none (PowerVR B-series: all
        // VK_ERROR_UNKNOWN, ~300 ms each). So one canary is built and awaited first, and a failure is
        // remembered per GPU + browser (`DIRECT_FAIL_KEY`): the next start skips the set.
        if remembered {
            crate::log_info!("direct output: skipped, its pipelines failed on this GPU before (localStorage {DIRECT_FAIL_KEY})");
            ldr_check.failed.borrow_mut().push("remembered".into());
        }
        if powervr_skip {
            crate::log_info!("direct output: skipped on a PowerVR GPU (its driver fails the set or loses the device); ?direct_powervr=1 forces it");
            ldr_check.failed.borrow_mut().push("remembered".into());
        }
        let ldr_pbr = match ldr_format.filter(|_| !remembered && !powervr_skip) {
            Some(f) => {
                if direct_fail.is_empty() {
                    DIRECT_ATTEMPT.with(|d| *d.borrow_mut() = Some(gpu_key.clone()));
                }
                let m = |k: u8, ts: bool, v: u8| make_pipeline_f(k, ts, v, Some(f));
                let canary = m(0, false, 0)?;
                // PowerVR B-series needs 2-3 s to fail it: wait up to 10 s (fast GPUs: a few ms). A
                // canary still unresolved then counts as failed for this start (not remembered).
                for _ in 0..2000 {
                    if ldr_check.pending.get() == 0 {
                        break;
                    }
                    sleep_ms(5).await;
                }
                if ldr_check.pending.get() > 0 {
                    crate::log_warn!("direct output: the driver has not built the canary pipeline after 10 s, {DIRECT_FALLBACK}");
                }
                if ldr_check.failed.borrow().is_empty() && ldr_check.pending.get() == 0 {
                    let main = [canary, m(0, true, 0)?, m(1, false, 0)?, m(1, true, 0)?, m(2, false, 0)?, m(2, true, 0)?];
                    let pre = [m(0, false, 1)?, m(0, true, 1)?, m(0, false, 2)?, m(0, true, 2)?];
                    let fade = [m(0, false, 4)?, m(0, true, 4)?, m(2, false, 3)?, m(2, true, 3)?];
                    Some((main, pre, fade, f))
                } else {
                    None
                }
            }
            None => None,
        };
        let ldr_format = ldr_pbr.as_ref().map(|p| p.3);
        let prepass_built = [make_pipeline_v(0, false, 1)?, make_pipeline_v(0, true, 1)?, make_pipeline_v(0, false, 2)?, make_pipeline_v(0, true, 2)?];
        let prepass_broken: [Rc<Cell<bool>>; 4] = std::array::from_fn(|i| prepass_built[i].1.clone());
        let prepass_pipelines: [GpuRenderPipeline; 4] = prepass_built.map(|b| b.0);
        let built = [
            make_pipeline(0, false)?,
            make_pipeline(0, true)?,
            make_pipeline(1, false)?,
            make_pipeline(1, true)?,
            make_pipeline(2, false)?,
            make_pipeline(2, true)?,
        ];
        let pipeline_broken: [Rc<Cell<bool>>; 6] = std::array::from_fn(|i| built[i].1.clone());
        let pipelines: [GpuRenderPipeline; 6] = built.map(|b| b.0);
        let fade_built = [make_pipeline_v(0, false, 4)?, make_pipeline_v(0, true, 4)?, make_pipeline_v(2, false, 3)?, make_pipeline_v(2, true, 3)?];
        let fade_broken: [Rc<Cell<bool>>; 4] = std::array::from_fn(|i| fade_built[i].1.clone());
        let fade_pipelines: [GpuRenderPipeline; 4] = fade_built.map(|b| b.0);

        let shadow_layout =
            device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[JsNullable::wrap(
                bgl0_shadow.clone(),
            )]));
        let svs = GpuVertexState::new(&shadow_module);
        svs.set_entry_point("vs_shadow");
        svs.set_buffers(&[JsNullable::wrap(vertex_layout())]);
        let sprim = GpuPrimitiveState::new();
        sprim.set_topology(GpuPrimitiveTopology::TriangleList);
        sprim.set_cull_mode(GpuCullMode::None);
        let sds = GpuDepthStencilState::new(SHADOW_FORMAT);
        sds.set_depth_write_enabled(true);
        sds.set_depth_compare(GpuCompareFunction::Less);
        sds.set_depth_bias(2);
        sds.set_depth_bias_slope_scale(2.0);
        let sdesc = GpuRenderPipelineDescriptor::new(&shadow_layout, &svs);
        sdesc.set_label("shadow");
        sdesc.set_primitive(&sprim);
        sdesc.set_depth_stencil(&sds);
        let shadow_pipeline = device.create_render_pipeline(&sdesc).map_err(js_err)?;
        let shadow_restore = Self::make_shadow_restore(&device)?;
        // Alpha-tested casters (foliage): same depth-only pass + a fragment stage that discards.
        let mask_layout = device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[
            JsNullable::wrap(bgl0_shadow.clone()),
            JsNullable::wrap(bgl_mat.clone()),
        ]));
        let mvs = GpuVertexState::new(&shadow_module);
        mvs.set_entry_point("vs_shadow_mask");
        mvs.set_buffers(&[JsNullable::wrap(vertex_layout())]);
        let mfs = GpuFragmentState::new(&shadow_module, &[]);
        mfs.set_entry_point("fs_shadow_mask");
        let mdesc = GpuRenderPipelineDescriptor::new(&mask_layout, &mvs);
        mdesc.set_label("shadow-mask");
        mdesc.set_primitive(&sprim);
        mdesc.set_depth_stencil(&sds);
        mdesc.set_fragment(&mfs);
        let shadow_mask_pipeline = device.create_render_pipeline(&mdesc).map_err(js_err)?;

        // --- Resources --------------------------------------------------------------------
        let globals_buf = device
            .create_buffer(&GpuBufferDescriptor::new(
                std::mem::size_of::<Globals>() as u32,
                gpu_buffer_usage::UNIFORM | gpu_buffer_usage::COPY_DST | gpu_buffer_usage::COPY_SRC,
            ))
            .map_err(js_err)?;
        let shadow_size = 2048;
        let st = GpuTextureDescriptor::new(
            SHADOW_FORMAT,
            &nums(&[shadow_size, shadow_size, MAX_CASCADES as u32]),
            gpu_texture_usage::RENDER_ATTACHMENT | gpu_texture_usage::TEXTURE_BINDING,
        );
        st.set_label("shadow-cascades");
        drop(st);
        let (_, shadow_view, shadow_layers) = Self::make_shadow_maps(&device, shadow_size, 1)?;
        // two sets of cascade slots: the second one is used while a stepped sun cross-fades
        let cascade_buf = device
            .create_buffer(&GpuBufferDescriptor::new(CASCADE_SLOT * 2 * MAX_CASCADES as u32, gpu_buffer_usage::UNIFORM | gpu_buffer_usage::COPY_DST))
            .map_err(js_err)?;
        let light_bufs = LightBufs::new(&device, 256, 16384)?;
        let sd = GpuSamplerDescriptor::new();
        sd.set_compare(GpuCompareFunction::Less);
        sd.set_mag_filter(GpuFilterMode::Linear);
        sd.set_min_filter(GpuFilterMode::Linear);
        let shadow_sampler = device.create_sampler_with_descriptor(&sd);
        let cd = GpuSamplerDescriptor::new();
        cd.set_mag_filter(GpuFilterMode::Linear);
        cd.set_min_filter(GpuFilterMode::Linear);
        cd.set_mipmap_filter(GpuMipmapFilterMode::Linear);
        cd.set_max_anisotropy(8); // settings.anisotropy (`sync_sampler`)
        cd.set_address_mode_u(GpuAddressMode::Repeat);
        cd.set_address_mode_v(GpuAddressMode::Repeat);
        let color_sampler = device.create_sampler_with_descriptor(&cd);

        // Mip generation: fullscreen triangle sampling the previous level (linear filter).
        let mip_module = device.create_shader_module(&GpuShaderModuleDescriptor::new(
            include_str!("shaders/mipgen.wgsl"),
        ));
        mip_module.set_label("mipgen.wgsl");
        crate::debug::report_shader_errors(&mip_module, "mipgen.wgsl");
        let mip_layout =
            device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[JsNullable::wrap(
                bgl1.clone(),
            )]));
        let mip_for = |fmt: GpuTextureFormat, label: &str| -> Result<GpuRenderPipeline, String> {
            let mvs = GpuVertexState::new(&mip_module);
            mvs.set_entry_point("vs");
            let mfs = GpuFragmentState::new(&mip_module, &[JsNullable::wrap(GpuColorTargetState::new(fmt))]);
            mfs.set_entry_point("fs");
            let mdesc = GpuRenderPipelineDescriptor::new(&mip_layout, &mvs);
            mdesc.set_label(label);
            mdesc.set_fragment(&mfs);
            device.create_render_pipeline(&mdesc).map_err(js_err)
        };
        let mip_pipeline = mip_for(GpuTextureFormat::Rgba8unormSrgb, "mipgen")?;
        let mip_pipeline_linear = mip_for(GpuTextureFormat::Rgba8unorm, "mipgen-linear")?;
        let md = GpuSamplerDescriptor::new();
        md.set_mag_filter(GpuFilterMode::Linear);
        md.set_min_filter(GpuFilterMode::Linear);
        let mip_sampler = device.create_sampler_with_descriptor(&md);

        let instance_cap = 1024;
        let instance_buf = Self::make_instance_buffer(&device, instance_cap)?;
        let visible_buf = Self::make_visible_buffer(&device, instance_cap)?;
        let sky_gpu = Self::make_sky(&device, common, &globals_buf)?;
        let (bind0, bind0_shadow) = Self::make_bind0(
            &device,
            &bgl0,
            &bgl0_shadow,
            &globals_buf,
            &instance_buf,
            &visible_buf,
            &shadow_view,
            &shadow_sampler,
            &light_bufs,
            &cascade_buf,
            &sky_gpu,
        );
        let cull = if gpu_cull_supported {
            match crate::gpu_cull::GpuCull::new(&device, samples).and_then(|c| Ok((c, gpu_scene::SceneGpu::new(&device)?))) {
                Ok(c) => Some(c),
                Err(e) => {
                    crate::log_warn!("GPU culling disabled: {e}");
                    None
                }
            }
        } else {
            crate::log_info!(
                "adapter lacks {}: CPU frustum culling + direct draws",
                crate::gpu_cull::FEATURE
            );
            None
        };
        let (cull, scene_gpu) = match cull {
            Some((c, s)) => (Some(c), Some(s)),
            None => (None, None),
        };

        let post = crate::post::Post::new(&device, format, common, &bgl0, &bgl0_t, DEPTH_FORMAT, samples, ldr_format, &ldr_check)?;
        let ldr = match (ldr_pbr, &post.sky_ldr, &post.particle_ldr, &post.blob_ldr) {
            (Some((main, pre, fade, f)), Some(sky), Some((pa, pb)), Some(bl)) => Some((
                ScenePipes {
                    rich: PbrSet::from_built(main.clone(), pre.clone(), fade.clone()),
                    pbr: vec![PbrSet::from_built(main, pre, fade)],
                    sky: sky.clone(),
                    particle_additive: pa.clone(),
                    particle_alpha: pb.clone(),
                    blob: bl.clone(),
                },
                f,
            )),
            _ => None,
        };
        let grass = crate::vegetation::GrassRenderer::new(&device, &pbr_module, &bgl0, &bgl_mat, crate::post::HDR_FORMAT, DEPTH_FORMAT, samples)?;
        let timing = if timing_supported {
            crate::gpu_timing::GpuTiming::new(&device).map_err(|e| crate::log_warn!("GPU timing disabled: {e}")).ok()
        } else {
            None
        };
        let mut r = Renderer {
            device,
            queue,
            context,
            pipelines,
            prepass_pipelines,
            prepass_broken,
            fade_pipelines,
            fade_broken,
            surfaces: Vec::new(),
            surface_gen: 0,
            pipes: Default::default(),
            skipped_sets: Cell::new(0),
            url_render: None,
            aniso_current: 8,
            lean_set: None,
            lean_pending: 0,
            lean_failed: 0,
            lean_gen: 0,
            pbr_src: pbr_src.clone(),
            pbr_build: pbr_build.clone(),
            prewarm_pending: true,
            prewarmed: false,
            warm_flags: (false, false),
            first_use_seen: 0,
            first_use_log: vec![],
            first_use_frame: 0,
            render_frames: 0,
            pipeline_broken,
            shadow_pipeline,
            shadow_mask_pipeline,
            bgl0,
            bgl0_shadow,
            bgl1,
            bgl_mat,
            bgl0_t,
            bind0_t: None,
            sky_gpu,
            sky_lut_key: [0.0; 10],
            pool: InstancePool::default(),
            scene: Default::default(),
            scene_gpu,
            material_ver: vec![],
            material_snap: vec![],
            material_touched: vec![],
            ids_gen: 0,
            ids_uploaded: vec![],
            scratch_ids: vec![],
            skybox: None,
            sky: Default::default(),
            globals_buf,
            instance_buf,
            visible_buf,
            cull,
            timing,
            immediate_gpu,
            gpu_culling_supported: gpu_cull_supported,
            instance_cap,
            ids_cap: instance_cap,
            bind0,
            bind0_shadow,
            shadow_view,
            shadow_layers,
            static_shadow: vec![],
            shadow_restore,
            shadow_size,
            shadow_sets: 1,
            shadow_dir: None,
            shadow_cur_set: 0,
            shadow_fade: None,
            shadow_step_count: 0,
            shadow_step_frame: 0,
            static_why: [0; 5],
            shadow_cache: Default::default(),
            shadow_frame: 0,
            hiz_auto: (0, 0, 0, 0, 0, 300),
            cascade_buf,
            light_bufs,
            shadow_sampler,
            color_sampler,
            msaa_view: None,
            samples,
            ldr,
            ldr_check,
            ldr_warm_pending: false,
            ldr_fail_stored: false,
            gpu_key,
            direct_fail_test: direct_fail == "1",
            frame_probe_armed: false,
            frame_probe_slot: 0,
            frame_probe_result: Rc::new(std::cell::RefCell::new(None)),
            frame_probe_canvas: probe_canvas,
            frame_probe_auto: if probe_canvas { 180 } else { 0 },
            depth_view: None,
            post,
            grass,
            targets: None,
            rtts: vec![],
            size: (0, 0),
            canvas_size: (0, 0),
            adapt: (0.0, 0.0, 0),
            adapt_last_change: -1e9,
            adapt_up_votes: 0,
            timing_strikes: 0,
            adapt_rendered: 0,
            pacing: Default::default(),
            timing_hidden: no_timing,
            last_drew: false,
            spike_seen: 0,
            spike_avg: 0.0,
            spike_logged: 0.0,
            spike_count: 0,
            slow: None,
            frame_interval_ms: 0.0,
            skip_since: None,
            external_copy_ok,
            meshes: vec![],
            free_meshes: vec![],
            materials: vec![],
            tex_views: vec![],
            impostor_gpu: None,
            empty_mesh_id: None,
            flat_normal: None,
            mat_groups: std::collections::HashMap::new(),
            start_ms: crate::log::now_ms(),
            frozen_time: None,
            tex_objects: vec![],
            mip_pipeline,
            mip_pipeline_linear,
            mip_sampler,
            settings: RenderSettings { gpu_slow_ms: slow_url, ..RenderSettings::default() },
            stats: FrameStats::default(),
            builtin: Builtins {
                cube: MeshId(0),
                sphere: MeshId(0),
                plane: MeshId(0),
                quad: MeshId(0),
                sphere_lod: Lod {
                    meshes: vec![],
                    distances: vec![],
                    cull_beyond: false,
                },
                default_material: MaterialId(0),
            },
            last_view_proj: Mat4::IDENTITY,
            pushers: [[0.0; 4]; MAX_PUSHERS],
            push_count: 0,
            shadow_mode_seen: (ShadowMode::Realtime, true),
        };
        r.create_white_texture()?;
        r.flat_normal = Some(r.create_solid(GpuTextureFormat::Rgba8unorm, (0.5, 0.5, 1.0, 1.0), "flat-normal")?);
        let cube = r.add_mesh("cube", &MeshData::cube(1.0));
        let sphere = r.add_mesh("sphere", &MeshData::sphere(0.5, 32, 16));
        let plane = r.add_mesh("plane", &MeshData::plane(1.0, 1.0));
        let quad = r.add_mesh("quad", &MeshData::quad());
        let s1 = r.add_mesh("sphere#lod1", &MeshData::sphere(0.5, 16, 8));
        let s2 = r.add_mesh("sphere#lod2", &MeshData::sphere(0.5, 8, 6));
        let sphere_lod = Lod {
            meshes: vec![sphere, s1, s2],
            distances: vec![12.0, 30.0],
            cull_beyond: false,
        };
        let default_material = r.add_material(Material {
            name: "default".into(),
            ..Default::default()
        });
        r.builtin = Builtins {
            cube,
            sphere,
            plane,
            quad,
            sphere_lod,
            default_material,
        };
        Ok(r)
    }

    fn make_instance_buffer(device: &GpuDevice, cap: u32) -> Result<GpuBuffer, String> {
        device
            .create_buffer(&GpuBufferDescriptor::new(
                cap * std::mem::size_of::<InstanceRaw>() as u32,
                gpu_buffer_usage::STORAGE | gpu_buffer_usage::COPY_DST | gpu_buffer_usage::COPY_SRC,
            ))
            .map_err(js_err)
    }

    fn make_visible_buffer(device: &GpuDevice, cap: u32) -> Result<GpuBuffer, String> {
        device
            .create_buffer(&GpuBufferDescriptor::new(
                cap * 4,
                gpu_buffer_usage::STORAGE | gpu_buffer_usage::COPY_DST,
            ))
            .map_err(js_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_bind0(
        device: &GpuDevice,
        bgl0: &GpuBindGroupLayout,
        bgl0_shadow: &GpuBindGroupLayout,
        globals: &GpuBuffer,
        instances: &GpuBuffer,
        visible: &GpuBuffer,
        shadow_view: &GpuTextureView,
        shadow_sampler: &GpuSampler,
        lb: &LightBufs,
        cascade_buf: &GpuBuffer,
        sky: &SkyGpu,
    ) -> (GpuBindGroup, Vec<GpuBindGroup>) {
        let full = device.create_bind_group(&GpuBindGroupDescriptor::new(
            &[
                GpuBindGroupEntry::new_with_gpu_buffer(0, globals),
                GpuBindGroupEntry::new_with_gpu_buffer(1, instances),
                GpuBindGroupEntry::new_with_gpu_texture_view(2, shadow_view),
                GpuBindGroupEntry::new(3, shadow_sampler),
                GpuBindGroupEntry::new_with_gpu_buffer(4, visible),
                GpuBindGroupEntry::new_with_gpu_buffer(6, &lb.lights),
                GpuBindGroupEntry::new_with_gpu_buffer(7, &lb.grid),
                GpuBindGroupEntry::new_with_gpu_buffer(8, &lb.indices),
                GpuBindGroupEntry::new_with_gpu_texture_view(10, &sky.lut_view),
                GpuBindGroupEntry::new(11, &sky.sampler),
                GpuBindGroupEntry::new_with_gpu_texture_view(12, &sky.skybox_view),
            ],
            bgl0,
        ));
        let shadow = (0..2 * MAX_CASCADES as u32)
            .map(|k| {
                let b = GpuBufferBinding::new(cascade_buf);
                b.set_offset(k * CASCADE_SLOT);
                b.set_size(64);
                device.create_bind_group(&GpuBindGroupDescriptor::new(
                    &[
                        GpuBindGroupEntry::new_with_gpu_buffer(0, globals),
                        GpuBindGroupEntry::new_with_gpu_buffer(1, instances),
                        GpuBindGroupEntry::new_with_gpu_buffer_binding(2, &b),
                        GpuBindGroupEntry::new_with_gpu_buffer(4, visible),
                    ],
                    bgl0_shadow,
                ))
            })
            .collect();
        (full, shadow)
    }

    /// Forget what the shadow layers hold (reallocated, or overwritten by another view).
    fn invalidate_shadow_cache(&mut self) {
        self.shadow_cache = Default::default();
    }

    /// Shadow-map array with `sets` x MAX_CASCADES layers (+ one attachment view per layer).
    fn make_shadow_maps(device: &GpuDevice, size: u32, sets: u32) -> Result<(GpuTexture, GpuTextureView, Vec<GpuTextureView>), String> {
        let layers = sets * MAX_CASCADES as u32;
        let st = GpuTextureDescriptor::new(SHADOW_FORMAT, &nums(&[size, size, layers]), gpu_texture_usage::RENDER_ATTACHMENT | gpu_texture_usage::TEXTURE_BINDING);
        st.set_label("shadow-cascades");
        let tex = device.create_texture(&st).map_err(js_err)?;
        let svd = GpuTextureViewDescriptor::new();
        svd.set_dimension(GpuTextureViewDimension::N2dArray);
        let view = tex.create_view_with_descriptor(&svd).map_err(js_err)?;
        let mut views = vec![];
        for k in 0..layers {
            let d = GpuTextureViewDescriptor::new();
            d.set_dimension(GpuTextureViewDimension::N2d);
            d.set_base_array_layer(k);
            d.set_array_layer_count(1);
            views.push(tex.create_view_with_descriptor(&d).map_err(js_err)?);
        }
        Ok((tex, view, views))
    }

    /// Attachment view of layer `layer`'s static shadow copy (allocated on first use).
    fn static_shadow_view(&mut self, layer: usize) -> Result<GpuTextureView, String> {
        if self.static_shadow.len() <= layer {
            self.static_shadow.resize(layer + 1, None);
        }
        if self.static_shadow[layer].is_none() {
            let d = GpuTextureDescriptor::new(SHADOW_FORMAT, &nums(&[self.shadow_size, self.shadow_size]), gpu_texture_usage::RENDER_ATTACHMENT | gpu_texture_usage::TEXTURE_BINDING);
            d.set_label("shadow-static");
            let view = self.device.create_texture(&d).map_err(js_err)?.create_view().map_err(js_err)?;
            let bg = self.device.create_bind_group(&GpuBindGroupDescriptor::new(&[GpuBindGroupEntry::new_with_gpu_texture_view(0, &view)], &self.shadow_restore.1));
            self.static_shadow[layer] = Some((view, bg));
        }
        Ok(self.static_shadow[layer].as_ref().unwrap().0.clone())
    }

    /// Pipeline that copies depth from a static shadow copy into the bound shadow layer, limited to
    /// the scissor rect (WebGPU only copies whole depth textures; the dirty part is tiny).
    fn make_shadow_restore(device: &GpuDevice) -> Result<(GpuRenderPipeline, GpuBindGroupLayout), String> {
        let code = "@group(0) @binding(0) var src: texture_depth_2d;\n\
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n\
              let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));\n\
              return vec4f(p * 2.0 - 1.0, 0.0, 1.0);\n\
            }\n\
            @fragment fn fs(@builtin(position) p: vec4f) -> @builtin(frag_depth) f32 {\n\
              return textureLoad(src, vec2i(p.xy), 0);\n\
            }\n";
        let module = device.create_shader_module(&GpuShaderModuleDescriptor::new(code));
        let e = GpuBindGroupLayoutEntry::new(0, gpu_shader_stage::FRAGMENT);
        let t = GpuTextureBindingLayout::new();
        t.set_sample_type(GpuTextureSampleType::Depth);
        e.set_texture(&t);
        let bgl = device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor::new(&[e])).map_err(js_err)?;
        let layout = device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[JsNullable::wrap(bgl.clone())]));
        let vs = GpuVertexState::new(&module);
        vs.set_entry_point("vs");
        let fs = GpuFragmentState::new(&module, &[]);
        fs.set_entry_point("fs");
        let ds = GpuDepthStencilState::new(SHADOW_FORMAT);
        ds.set_depth_write_enabled(true);
        ds.set_depth_compare(GpuCompareFunction::Always);
        let d = GpuRenderPipelineDescriptor::new(&layout, &vs);
        d.set_label("shadow-restore");
        d.set_fragment(&fs);
        d.set_depth_stencil(&ds);
        Ok((device.create_render_pipeline(&d).map_err(js_err)?, bgl))
    }

    /// Builds what a game reaches only later, during a loading screen instead of mid-game: on the next
    /// frame every pipeline variant (alpha mask, blend, solid fade, depth-equal)
    /// draws one triangle into a 1x1 scissor (mobile drivers compile on first draw: tens of ms each)
    /// and, with a moving sun
    /// (`day_cycle`, `shadow_step_deg` and `shadow_fade_ms` > 0), the second shadow-map set. Runs once
    /// by itself on the first frame; call it again after changing those settings. API: `prewarm`.
    pub fn prewarm(&mut self) {
        self.prewarm_pending = true;
    }

    /// Registers a game surface shader: WGSL that defines `fn surface(s: SurfaceIn) -> SurfaceOut` (plus its own
    /// helpers, best prefixed) and replaces the texture / normal-map / parallax block of the PBR shading for every
    /// material with `surface: Some(id)`; lighting, shadows, fog and tonemap stay the engine's (see `SurfaceIn` /
    /// `SurfaceOut` / `surface_defaults` in shaders/pbr.wgsl). The engine builds a module of pbr.wgsl with the
    /// snippet in place of the default hook and its full pipeline set (opaque, mask, blend, prepass, solid fade,
    /// direct output when that set exists), prewarmed on the next frame. The material's three texture slots
    /// (`base_tex`, `normal_tex`, `height_tex` + `base_sampler`) are free for the snippet. Sample with
    /// `textureSampleGrad(.., s.duvx, s.duvy)` or `textureSampleLevel` (the blend entry calls it in non-uniform
    /// control flow). Registering the same name again replaces the shader in place (same id, live reload).
    /// Compile errors land in the log / error overlay with line numbers of the patched module.
    pub fn add_surface_shader(&mut self, name: &str, wgsl: &str) -> Result<SurfaceShaderId, String> {
        let existing = self.surfaces.iter().position(|s| s.name == name);
        if existing.is_none() && self.surfaces.len() as u32 >= MAX_SURFACE_SHADERS {
            return Err(format!("surface shader {name}: at most {MAX_SURFACE_SHADERS}"));
        }
        let (a, b) = ("// SURFACE_HOOK_BEGIN", "// SURFACE_HOOK_END");
        let (Some(i), Some(j)) = (self.pbr_src.find(a), self.pbr_src.find(b)) else {
            return Err("pbr.wgsl has no surface hook markers".into());
        };
        let src = format!("{}// surface shader {name}\nconst SURFACE_HOOK: bool = true;\n{wgsl}\n{}", &self.pbr_src[..i], &self.pbr_src[j + b.len()..]);
        let module = self.device.create_shader_module(&GpuShaderModuleDescriptor::new(&src));
        let label = format!("surf-{name}");
        module.set_label(&label);
        crate::debug::report_shader_errors(&module, &format!("surface shader {name}"));
        // Compiled asynchronously (createRenderPipelineAsync, Dawn's worker threads): a synchronous
        // createRenderPipeline stalls Chrome's GPU process at the next frame until all 28 are built (1.3 s in
        // the demo for a shader not in Dawn's cache). The set is drawn once every pipeline arrived
        // (`install_pipelines`); until then its draws are skipped.
        let id = existing.unwrap_or(self.surfaces.len());
        self.surface_gen += 1;
        let gen = self.surface_gen;
        // the direct-output set follows the HDR set (`start_deferred_ldr`), and only on a GPU that built
        // the built-in one: a PowerVR phone rejected all 28 at once while its driver failed direct output
        let ldr_wanted = self.ldr.is_some() && self.ldr_check.failed.borrow().is_empty();
        let hdr = self.start_pbr_set(&module, &label, None, id, gen);
        let mut s = SurfaceShader {
            name: name.to_string(),
            wgsl: wgsl.to_string(),
            hdr,
            ldr: None,
            gen,
            requested_ms: crate::pipelines::now_ms(),
            pending: PBR_SLOTS.len() as u8,
            ldr_pending: 0,
            failed: 0,
            late: false,
            prev: None,
            module,
            ldr_wanted,
            plain: false,
        };
        match existing {
            Some(k) => {
                // a replaced set's outstanding direct-output compiles no longer count
                let old = &self.surfaces[k];
                self.ldr_check.pending.set(self.ldr_check.pending.get().saturating_sub(old.ldr_pending as u32));
                // live edit: the old version stays on screen until the new one is ready
                s.prev = if old.pending == 0 { Some((old.hdr.clone(), old.ldr.clone())) } else { old.prev.clone() };
                self.surfaces[k] = s;
            }
            None => self.surfaces.push(s),
        }
        crate::log_info!("surface shader {name}: id {id}, compiling {} pipelines{} (async)", PBR_SLOTS.len(), if ldr_wanted { " + 14 direct output after them" } else { "" });
        Ok(SurfaceShaderId(id as u32))
    }

    /// Starts the async compiles of one surface shader's set; until they arrive the slots hold the
    /// built-in set's pipelines as placeholders (never drawn: every HDR flag is set).
    fn start_pbr_set(&mut self, module: &GpuShaderModule, label: &str, ldr: Option<GpuTextureFormat>, id: usize, gen: u64) -> PbrSet {
        let mut set = match ldr {
            Some(_) => self.ldr.as_ref().map(|(p, _)| p.pbr[0].clone()).unwrap_or_else(|| self.builtin_set()),
            None => self.builtin_set(),
        };
        set.pipeline_broken = std::array::from_fn(|_| Rc::new(Cell::new(ldr.is_none())));
        set.prepass_broken = std::array::from_fn(|_| Rc::new(Cell::new(ldr.is_none())));
        set.fade_broken = std::array::from_fn(|_| Rc::new(Cell::new(ldr.is_none())));
        for (i, &(k, ts, v)) in PBR_SLOTS.iter().enumerate() {
            let (desc, l) = pbr_pipeline_desc(&self.pbr_build, module, label, k, ts, v, ldr);
            let key = crate::pipelines::PipeKey { surface: id as u32, gen, ldr: ldr.is_some(), slot: i as u8 };
            self.pipes.start(&self.device, &desc, &l, key, self.render_frames);
        }
        set
    }

    /// Colour sampler with `settings.anisotropy`; the material bind groups are rebuilt lazily.
    fn sync_sampler(&mut self) {
        let a = self.settings.anisotropy.clamp(1, 16);
        if a == self.aniso_current {
            return;
        }
        let cd = GpuSamplerDescriptor::new();
        cd.set_mag_filter(GpuFilterMode::Linear);
        cd.set_min_filter(GpuFilterMode::Linear);
        cd.set_mipmap_filter(GpuMipmapFilterMode::Linear);
        cd.set_max_anisotropy(a as u16);
        cd.set_address_mode_u(GpuAddressMode::Repeat);
        cd.set_address_mode_v(GpuAddressMode::Repeat);
        self.color_sampler = self.device.create_sampler_with_descriptor(&cd);
        self.mat_groups.clear();
        self.aniso_current = a;
        crate::log_info!("colour sampler: anisotropy {a}");
    }

    /// The built-in set the main view draws with (`settings.pbr_lean`: the lean one once it is ready and
    /// none of it failed).
    fn base_set(&self) -> PbrSet {
        match &self.lean_set {
            Some(l) if (self.settings.pbr_lean || self.settings.pbr_auto_lean) && self.lean_pending == 0 && self.lean_failed == 0 => l.clone(),
            _ => self.builtin_set(),
        }
    }

    /// The set of [`RICH_SID`] materials: the full one (lean only with `settings.pbr_lean`).
    fn rich_set(&self) -> PbrSet {
        match &self.lean_set {
            Some(l) if self.settings.pbr_lean && self.lean_pending == 0 && self.lean_failed == 0 => l.clone(),
            _ => self.builtin_set(),
        }
    }

    fn builtin_set(&self) -> PbrSet {
        PbrSet {
            pipelines: self.pipelines.clone(),
            pipeline_broken: self.pipeline_broken.clone(),
            prepass: self.prepass_pipelines.clone(),
            prepass_broken: self.prepass_broken.clone(),
            fade: self.fade_pipelines.clone(),
            fade_broken: self.fade_broken.clone(),
        }
    }

    /// Installs the pipelines whose async compile finished (start of a frame). A surface set becomes
    /// drawable when its last HDR pipeline arrived; then it is prewarmed like a new set used to be.
    fn install_pipelines(&mut self) {
        let surfaces = &self.surfaces;
        let lean_gen = self.lean_gen;
        let done = self.pipes.take_done(|k| (k.surface == LEAN_SET && k.gen == lean_gen) || surfaces.get(k.surface as usize).is_some_and(|s| s.gen == k.gen));
        let mut bump: Vec<u32> = Vec::new();
        for (k, label, r) in done {
            if k.surface == LEAN_SET {
                let Some(set) = self.lean_set.as_mut() else { continue };
                self.lean_pending = self.lean_pending.saturating_sub(1);
                match r {
                    Ok(p) => *set.slot_mut(k.slot as usize).0 = p,
                    Err(m) => {
                        self.lean_failed |= 1 << k.slot;
                        crate::log_warn!("pbr_lean: pipeline \"{label}\" failed, the full one draws instead: {m}");
                    }
                }
                if self.lean_pending == 0 {
                    for i in 0..PBR_SLOTS.len() {
                        set.slot_mut(i).1.set(false);
                    }
                    crate::log_info!("pbr_lean: lean pipelines ready ({})", self.pbr_build.lean.describe());
                    self.prewarm_pending = true;
                }
                continue;
            }
            let s = &mut self.surfaces[k.surface as usize];
            let slot = k.slot as usize;
            if k.ldr {
                s.ldr_pending = s.ldr_pending.saturating_sub(1);
                self.ldr_check.pending.set(self.ldr_check.pending.get().saturating_sub(1));
                match r {
                    Ok(p) => {
                        if let Some(set) = s.ldr.as_mut() {
                            *set.slot_mut(slot).0 = p;
                        }
                    }
                    Err(m) => {
                        crate::log_warn!("WebGPU: render pipeline \"{label}\" failed on this GPU, {DIRECT_FALLBACK}: {m}");
                        self.ldr_check.failed.borrow_mut().push(label);
                    }
                }
                if s.ldr_pending == 0 && s.ldr.is_some() {
                    self.ldr_warm_pending = true;
                    if s.pending == 0 {
                        s.prev = None;
                    }
                }
                continue;
            }
            s.pending = s.pending.saturating_sub(1);
            match r {
                Ok(p) => *s.hdr.slot_mut(slot).0 = p,
                Err(m) if m.ends_with("(internal)") => {
                    // the device's fault, not the shader's (retried once already): no overlay
                    s.failed |= 1 << slot;
                    crate::log_warn!("WebGPU: render pipeline \"{label}\" failed on this GPU: {m}");
                }
                Err(m) => {
                    s.failed |= 1 << slot;
                    crate::log_error!("WebGPU: render pipeline \"{label}\" failed: {m}");
                    crate::debug::show_error_overlay(&format!("Render pipeline \"{label}\" failed"), &m);
                }
            }
            if s.pending == 0 {
                for i in 0..PBR_SLOTS.len() {
                    s.hdr.slot_mut(i).1.set(s.failed & (1 << i) != 0);
                }
                let ms = crate::pipelines::now_ms() - s.requested_ms;
                let failed = if s.failed != 0 { format!(", {} failed", s.failed.count_ones()) } else { String::new() };
                crate::log_info!("surface shader {}: {} pipelines ready after {ms:.0} ms{failed}", s.name, PBR_SLOTS.len() - s.failed.count_ones() as usize);
                self.prewarm_pending = true;
                let bit = 1u64 << k.surface.min(63);
                if s.failed != 0 {
                    // drawing only some variants would make its materials vanish in some passes
                    s.plain = true;
                    s.ldr_wanted = false;
                    s.prev = None;
                    crate::log_warn!("surface shader {}: {} of {} pipelines failed on this GPU, its materials render with the plain PBR shading (as surface = none)", s.name, s.failed.count_ones(), PBR_SLOTS.len());
                    PLAIN_SURFACES.with(|p| p.set(p.get() | bit));
                    bump.push(k.surface);
                } else if PLAIN_SURFACES.with(|p| p.get() & bit != 0) {
                    s.plain = false;
                    PLAIN_SURFACES.with(|p| p.set(p.get() & !bit));
                    bump.push(k.surface);
                }
                if s.ldr_pending == 0 {
                    s.prev = None;
                }
            }
        }
        for id in bump {
            self.bump_surface_materials(id);
        }
        self.start_deferred_ldr();
        self.pipes.pump(&self.device);
    }

    /// Materials using surface shader `id` render differently now (plain fallback on / off): their
    /// entities' records are rebuilt.
    fn bump_surface_materials(&mut self, id: u32) {
        for (i, m) in self.materials.iter().enumerate() {
            if m.surface == Some(SurfaceShaderId(id)) {
                self.material_ver[i] = self.material_ver[i].wrapping_add(1);
            }
        }
    }

    /// Starts one waiting direct-output set of a surface shader, once the built-in direct-output set is
    /// known to work, nothing else of it is compiling and the shader's HDR set is ready (one at a time).
    fn start_deferred_ldr(&mut self) {
        if !self.ldr_check.failed.borrow().is_empty() {
            for s in &mut self.surfaces {
                s.ldr_wanted = false;
            }
            return;
        }
        let Some(f) = self.ldr.as_ref().map(|(_, f)| *f) else { return };
        if !self.ldr_check.healthy() {
            return;
        }
        let Some(i) = self.surfaces.iter().position(|s| s.ldr_wanted && s.ldr.is_none() && s.pending == 0 && !s.plain) else { return };
        let (module, label, gen) = (self.surfaces[i].module.clone(), format!("surf-{}", self.surfaces[i].name), self.surfaces[i].gen);
        let set = self.start_pbr_set(&module, &label, Some(f), i, gen);
        let n = PBR_SLOTS.len() as u8;
        self.ldr_check.pending.set(self.ldr_check.pending.get() + n as u32);
        let s = &mut self.surfaces[i];
        s.ldr = Some(set);
        s.ldr_pending = n;
        s.ldr_wanted = false;
        crate::log_info!("surface shader {}: compiling {n} direct-output pipelines (async)", s.name);
    }

    /// A draw of pipeline set `set` was skipped (pipeline broken or still compiling).
    fn note_skipped_set(&self, main: bool, set: usize) {
        if main {
            self.skipped_sets.set(self.skipped_sets.get() | 1u64 << set.min(63));
        }
    }

    /// End of a main frame: sets still compiling whose draws were skipped are "late" (logged once each).
    fn report_late_pipelines(&mut self) {
        let bits = self.skipped_sets.replace(0);
        if bits == 0 {
            return;
        }
        let now = crate::pipelines::now_ms();
        for (i, s) in self.surfaces.iter_mut().enumerate() {
            if bits & (1u64 << (i + 1).min(63)) != 0 && !s.drawable() && !s.late {
                s.late = true;
                let msg = format!(
                    "late pipeline: surface shader {} (surf-{}-*, {} of {} still compiling, requested {:.0} ms ago): its draws are skipped until ready; register it while loading and wait for renderer.pipelines_pending() == 0",
                    s.name, s.name, s.pending, PBR_SLOTS.len(), now - s.requested_ms
                );
                crate::log_warn!("{msg}");
                self.pipes.late.push(msg);
            }
        }
    }

    /// Pipelines still compiling asynchronously (surface shaders, direct output included). A loading
    /// screen waits for 0.
    pub fn pipelines_pending(&self) -> usize {
        self.surfaces.iter().map(|s| (s.pending + s.ldr_pending) as usize + if s.ldr_wanted { PBR_SLOTS.len() } else { 0 }).sum::<usize>() + self.lean_pending as usize
    }

    /// (compiled, requested) of the async pipelines of the registered surface shaders: progress for a
    /// loading bar.
    pub fn pipeline_progress(&self) -> (usize, usize) {
        let total: usize = self.surfaces.iter().map(|s| if s.ldr.is_some() || s.ldr_wanted { 2 * PBR_SLOTS.len() } else { PBR_SLOTS.len() }).sum::<usize>()
            + if self.lean_set.is_some() { PBR_SLOTS.len() } else { 0 };
        (total - self.pipelines_pending(), total)
    }

    /// `surface_shader` command: id, name, source size, broken pipelines per set.
    pub(crate) fn surface_shaders_info(&self) -> Vec<serde_json::Value> {
        let broken = |s: &PbrSet| s.pipeline_broken.iter().chain(s.prepass_broken.iter()).chain(s.fade_broken.iter()).filter(|b| b.get()).count();
        self.surfaces
            .iter()
            .enumerate()
            .map(|(i, s)| serde_json::json!({"id": i, "name": s.name, "wgsl_bytes": s.wgsl.len(), "broken": if s.pending > 0 { s.failed.count_ones() as usize } else { broken(&s.hdr) }, "pending": s.pending + s.ldr_pending + if s.ldr_wanted { PBR_SLOTS.len() as u8 } else { 0 }, "ready": s.pending == 0, "plain": s.plain, "direct_output": s.ldr.is_some() || s.ldr_wanted}))
            .collect()
    }

    /// A registered surface shader by name.
    pub fn surface_shader(&self, name: &str) -> Option<SurfaceShaderId> {
        self.surfaces.iter().position(|s| s.name == name).map(|i| SurfaceShaderId(i as u32))
    }

    /// The direct-output set plus every surface shader's (its HDR-free fallback: the built-in LDR set).
    fn ldr_pipes(&self, p: &ScenePipes) -> ScenePipes {
        let mut p = p.clone();
        let base = p.pbr[0].clone();
        p.rich = base.clone();
        p.pbr.extend(self.surfaces.iter().map(|s| s.drawn_ldr().cloned().unwrap_or_else(|| base.clone())));
        p
    }

    /// Notes the first real use of a lazily reached path; logged with the next frame's interval.
    fn first_use(&mut self, bit: u32, name: &'static str) {
        if self.first_use_seen & bit == 0 {
            self.first_use_seen |= bit;
            self.first_use_log.push(name);
            self.first_use_frame = self.render_frames;
        }
    }

    /// Whether the direct-output pipeline set exists (`RenderConfig { msaa: 1, direct_output: true }`).
    pub fn direct_output_built(&self) -> bool {
        self.ldr.is_some()
    }

    /// The HDR pipeline set (see `ScenePipes`).
    fn hdr_pipes(&self) -> ScenePipes {
        let mut pbr = vec![self.base_set()];
        pbr.extend(self.surfaces.iter().map(|s| s.drawn_hdr().clone()));
        ScenePipes {
            rich: self.rich_set(),
            pbr,
            sky: self.post.sky_pipeline.clone(),
            particle_additive: self.post.particle_additive.clone(),
            particle_alpha: self.post.particle_alpha.clone(),
            blob: self.post.blob.clone(),
        }
    }

    /// `frame_probe`: echoes of Globals, one Instance record and the cull Params + centre pixels (see
    /// `crate::frame_probe`), encoded into this frame's command encoder.
    fn encode_frame_probe(&self, encoder: &GpuCommandEncoder, stats: &FrameStats, gpu: bool, direct: bool) -> crate::frame_probe::Pending {
        use crate::frame_probe::EchoSpec;
        let common = include_str!("shaders/common.wgsl");
        let cull_src = include_str!("shaders/cull.wgsl");
        let inst_size = std::mem::size_of::<InstanceRaw>() as u32;
        let slot = self.frame_probe_slot;
        let mut specs = vec![EchoSpec {
            label: "globals",
            prefix: common,
            struct_name: "Globals",
            access: "g".into(),
            buffer: &self.globals_buf,
            binding: 0,
            uniform: true,
            byte_offset: 0,
        }];
        if (slot as f64 + 1.0) * inst_size as f64 <= self.instance_buf.size() {
            specs.push(EchoSpec {
                label: "instance",
                prefix: common,
                struct_name: "Instance",
                access: format!("instances[{slot}u]"),
                buffer: &self.instance_buf,
                binding: 1,
                uniform: false,
                byte_offset: slot * inst_size,
            });
        }
        if let Some(sg) = self.scene_gpu.as_ref() {
            specs.push(EchoSpec {
                label: "cull_params",
                prefix: cull_src,
                struct_name: "Params",
                access: "p".into(),
                buffer: sg.params_buffer(),
                binding: 0,
                uniform: true,
                byte_offset: 0,
            });
        }
        let canvas = if self.frame_probe_canvas { self.context.get_current_texture().ok() } else { None };
        let mut pixels = Vec::new();
        if let Some(t) = self.targets.as_ref().filter(|_| !direct) {
            pixels.push(("hdr_centre", &t.hdr_tex, (t.size.0 / 2, t.size.1 / 2)));
        }
        if let Some(c) = canvas.as_ref() {
            pixels.push(("canvas_centre", c, (c.width() / 2, c.height() / 2)));
        }
        let info = serde_json::json!({
            "gpu_culling": gpu, "direct_output": direct, "size": [self.size.0, self.size.1],
            "gpu_frustum_culled": stats.gpu_frustum_culled, "gpu_occluded": stats.gpu_occluded, "gpu_visible": stats.gpu_visible,
            "gpu_triangles": stats.gpu_triangles, "instance_slot": slot, "canvas_copy": self.frame_probe_canvas,
            "rust_bytes": {"globals": std::mem::size_of::<Globals>(), "instance": inst_size},
        });
        crate::frame_probe::encode(&self.device, encoder, &specs, &pixels, info)
    }

    /// Why this view cannot use the direct output ("" = it can): something the composite would add.
    fn direct_blocked(&self, main: bool, has_water: bool, grass_blades: u32) -> &'static str {
        let s = &self.settings;
        if !main {
            "render texture"
        } else if !s.direct_output {
            "off"
        } else if !self.ldr_check.failed.borrow().is_empty() {
            "pipeline"
        } else if self.ldr.is_none() {
            "not built"
        } else if self.ldr_check.pending.get() > 0 || self.surfaces.iter().any(|s| s.ldr_wanted) {
            "pipeline pending"
        } else if s.debug_view != 0 {
            "debug_view"
        } else if s.bloom {
            "bloom"
        } else if s.fxaa {
            "fxaa"
        } else if s.depth_darkening > 0.0 {
            "depth_darkening"
        } else if s.lens_flare > 0.0 {
            "lens_flare"
        } else if s.grade != crate::post::Grade::default() {
            "grade"
        } else if s.grain > 0.0 {
            "grain"
        } else if s.vignette_radius > 0.0 {
            "vignette_radius"
        } else if has_water {
            "water"
        } else if grass_blades > 0 {
            "grass"
        } else {
            ""
        }
    }

    /// Clear colour of the direct output: exposure, ACES, saturation (linear, the sRGB view encodes).
    fn ldr_clear(&self, c: Vec3) -> Vec3 {
        let s = &self.settings;
        let x = c.max(Vec3::ZERO) * s.exposure * self.sky.exposure_mul;
        let m = ((x * (x * 2.51 + 0.03)) / (x * (x * 2.43 + 0.59) + 0.14)).clamp(Vec3::ZERO, Vec3::ONE);
        let l = m.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        (Vec3::splat(l) + (m - Vec3::splat(l)) * s.saturation).clamp(Vec3::ZERO, Vec3::ONE)
    }

    /// One triangle per direct-output pipeline into a 1x1 colour (canvas view format) + depth target.
    fn prewarm_ldr(&self, encoder: &GpuCommandEncoder, lp: &ScenePipes, format: GpuTextureFormat, mg: &GpuBindGroup, mesh: usize) -> Result<(), String> {
        use gpu_texture_usage::RENDER_ATTACHMENT as RA;
        let tex = |f: GpuTextureFormat| self.device.create_texture(&GpuTextureDescriptor::new(f, &nums(&[1, 1]), RA)).map_err(js_err)?.create_view().map_err(js_err);
        let (color, depth) = (tex(format)?, tex(DEPTH_FORMAT)?);
        let att = GpuRenderPassColorAttachment::new_with_gpu_texture_view(GpuLoadOp::Clear, GpuStoreOp::Discard, &color);
        let datt = GpuRenderPassDepthStencilAttachment::new_with_gpu_texture_view(&depth);
        datt.set_depth_clear_value(1.0);
        datt.set_depth_load_op(GpuLoadOp::Clear);
        datt.set_depth_store_op(GpuStoreOp::Discard);
        let desc = GpuRenderPassDescriptor::new(&[JsNullable::wrap(att)]);
        desc.set_depth_stencil_attachment(&datt);
        desc.set_label("prewarm-direct");
        let pass = encoder.begin_render_pass(&desc).map_err(js_err)?;
        let m = &self.meshes[mesh];
        let tri = |p: &GpuRenderPipeline| {
            pass.set_pipeline(p);
            pass.set_bind_group(1, Some(mg));
            pass.set_vertex_buffer(0, Some(&m.vb));
            pass.set_index_buffer(&m.ib, GpuIndexFormat::Uint32);
            pass.draw_indexed_with_instance_count_and_first_index_and_base_vertex_and_first_instance(3, 1, 0, 0, 0);
        };
        pass.set_bind_group(0, Some(&self.bind0));
        for s in &lp.pbr {
            for i in 0..4 {
                if !s.pipeline_broken[i].get() {
                    tri(&s.pipelines[i]);
                }
            }
            for i in 0..4 {
                if !s.prepass_broken[i].get() {
                    tri(&s.prepass[i]);
                }
            }
        }
        pass.set_pipeline(&lp.sky);
        pass.draw(3);
        if let Some(b0t) = &self.bind0_t {
            pass.set_bind_group(0, Some(b0t));
            for s in &lp.pbr {
                for i in 4..6 {
                    if !s.pipeline_broken[i].get() {
                        tri(&s.pipelines[i]);
                    }
                }
                if self.settings.solid_fade {
                    tri(&s.fade[2]);
                    tri(&s.fade[3]);
                }
            }
            pass.set_bind_group(1, Some(&self.post.particle_group));
            pass.set_pipeline(&lp.particle_additive);
            pass.draw_with_instance_count_and_first_vertex_and_first_instance(6, 1, 0, 0);
            pass.set_pipeline(&lp.particle_alpha);
            pass.draw_with_instance_count_and_first_vertex_and_first_instance(6, 1, 0, 0);
            pass.set_pipeline(&lp.blob);
            pass.draw_with_instance_count_and_first_vertex_and_first_instance(6, 1, 0, 0);
        }
        pass.end();
        Ok(())
    }

    /// Draws one triangle of the first usable mesh with `pipeline` into a 1x1 scissor (prewarm).
    fn warm_draw(&self, pass: &GpuRenderPassEncoder, pipeline: &GpuRenderPipeline, mg: &GpuBindGroup, mesh: usize) {
        let m = &self.meshes[mesh];
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, Some(mg));
        pass.set_vertex_buffer(0, Some(&m.vb));
        pass.set_index_buffer(&m.ib, GpuIndexFormat::Uint32);
        pass.set_scissor_rect(0, 0, 1, 1);
        pass.draw_indexed_with_instance_count_and_first_index_and_base_vertex_and_first_instance(3, 1, 0, 0, 0);
        pass.set_scissor_rect(0, 0, self.size.0.max(1), self.size.1.max(1));
    }

    /// Allocates the second shadow-map set (cross-fading a stepped sun). False if that failed.
    fn ensure_two_shadow_sets(&mut self) -> bool {
        if self.shadow_sets >= 2 {
            return true;
        }
        if !self.prewarm_pending {
            self.first_use(4, "second shadow-map set");
        }
        match Self::make_shadow_maps(&self.device, self.shadow_size, 2) {
            Ok((_, view, layers)) => {
                self.shadow_view = view;
                self.shadow_layers = layers;
                self.shadow_sets = 2;
                self.shadow_cache = Default::default();
                self.rebuild_bind0();
                true
            }
            Err(e) => {
                crate::log_warn!("second shadow-map set: {e} (stepped sun jumps instead of fading)");
                false
            }
        }
    }

    /// Sky LUT target + pipeline (uniform globals only), sky sampler, 1x1 skybox placeholder.
    fn make_sky(device: &GpuDevice, common: &str, globals: &GpuBuffer) -> Result<SkyGpu, String> {
        use gpu_texture_usage::{RENDER_ATTACHMENT as RA, TEXTURE_BINDING as TB};
        let td = GpuTextureDescriptor::new(crate::post::HDR_FORMAT, &nums(&[SKY_LUT_SIZE.0, SKY_LUT_SIZE.1]), RA | TB);
        td.set_label("sky-lut");
        let lut_view = device.create_texture(&td).map_err(js_err)?.create_view().map_err(js_err)?;
        let bd = GpuTextureDescriptor::new(crate::post::HDR_FORMAT, &nums(&[1, 1]), TB);
        bd.set_label("skybox-none");
        let skybox_view = device.create_texture(&bd).map_err(js_err)?.create_view().map_err(js_err)?;
        let sd = GpuSamplerDescriptor::new();
        sd.set_mag_filter(GpuFilterMode::Linear);
        sd.set_min_filter(GpuFilterMode::Linear);
        sd.set_address_mode_u(GpuAddressMode::Repeat);
        sd.set_address_mode_v(GpuAddressMode::ClampToEdge);
        let sampler = device.create_sampler_with_descriptor(&sd);
        let e = GpuBindGroupLayoutEntry::new(0, gpu_shader_stage::VERTEX | gpu_shader_stage::FRAGMENT);
        let b = GpuBufferBindingLayout::new();
        b.set_type(GpuBufferBindingType::Uniform);
        e.set_buffer(&b);
        let bgl = device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor::new(&[e])).map_err(js_err)?;
        let src = format!("{common}\n{}", include_str!("shaders/sky_lut.wgsl"));
        let module = device.create_shader_module(&GpuShaderModuleDescriptor::new(&src));
        module.set_label("sky_lut.wgsl");
        crate::debug::report_shader_errors(&module, "sky_lut.wgsl");
        let layout = device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[JsNullable::wrap(bgl.clone())]));
        let vs = GpuVertexState::new(&module);
        vs.set_entry_point("vs_lut");
        let fs = GpuFragmentState::new(&module, &[JsNullable::wrap(GpuColorTargetState::new(crate::post::HDR_FORMAT))]);
        fs.set_entry_point("fs_lut");
        let d = GpuRenderPipelineDescriptor::new(&layout, &vs);
        d.set_label("sky-lut");
        d.set_fragment(&fs);
        let pipeline = device.create_render_pipeline(&d).map_err(js_err)?;
        let group = device.create_bind_group(&GpuBindGroupDescriptor::new(&[GpuBindGroupEntry::new_with_gpu_buffer(0, globals)], &bgl));
        Ok(SkyGpu { lut_view, sampler, skybox_view, pipeline, group })
    }

    /// Lens flare parameters for the composite pass: sun position on screen, strength (fades as the
    /// sun leaves the screen, sets or is off), disk radius, colour and the brightness an unblocked
    /// sun disk has in the HDR image (the shader compares against it to find clouds/objects in front).
    fn lens_flare(&self, view_proj: Mat4, cam_pos: Vec3) -> ([f32; 4], [f32; 4]) {
        let s = &self.settings;
        let sun = self.sky.sun.normalize_or(Vec3::Y);
        if s.lens_flare <= 0.0 || !s.sky || s.sun_size_deg <= 0.0 || sun.y < -0.02 {
            return ([0.0; 4], [0.0; 4]);
        }
        let project = |d: Vec3| {
            let c = view_proj * (cam_pos + d * 1000.0).extend(1.0);
            (c.w > 0.0).then(|| glam::Vec2::new(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5))
        };
        let Some(uv) = project(sun) else { return ([0.0; 4], [0.0; 4]) };
        let side = sun.cross(Vec3::Y).normalize_or(Vec3::X);
        let edge = project((sun + side * s.sun_size_deg.to_radians().tan()).normalize()).unwrap_or(uv);
        let aspect = self.size.0 as f32 / self.size.1.max(1) as f32;
        let radius = ((edge - uv) * glam::Vec2::new(aspect, 1.0)).length().max(1e-4);
        // fade out as the sun leaves the screen (ghosts would swing wildly) and near the horizon
        let out = (uv - glam::Vec2::splat(0.5)).abs().max_element();
        let on_screen = 1.0 - ((out - 0.45) / 0.2).clamp(0.0, 1.0);
        let col = self.sky.sun_radiance;
        let lum = col.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        if on_screen <= 0.0 || lum <= 1e-4 {
            return ([0.0; 4], [0.0; 4]);
        }
        let tint = col / col.max_element().max(1e-4);
        let strength = s.lens_flare * on_screen * (lum / 3.0).clamp(0.0, 1.0) * self.sky.daylight.max(0.15);
        // sun_disk() in common.wgsl: radiance * 12, limb-darkened to ~0.8 inside
        ([uv.x, uv.y, strength, radius], [tint.x, tint.y, tint.z, lum * 12.0 * 0.8])
    }

    /// Equirectangular skybox image (a texture from `add_texture_*` / `ctx.load_skybox`), or None.
    /// Blended over the procedural sky by `skybox_blend` (day) / `skybox_night_blend` (night).
    pub fn set_skybox(&mut self, tex: Option<TextureId>) {
        // public texture ids are offset by one (index 0 = internal white texture)
        self.skybox = tex.filter(|t| (t.0 as usize + 1) < self.tex_views.len());
        if let Some(t) = self.skybox {
            self.sky_gpu.skybox_view = self.tex_views[t.0 as usize + 1].clone();
        }
        self.rebuild_bind0();
    }

    pub fn skybox(&self) -> Option<TextureId> {
        self.skybox
    }

    fn rebuild_bind0(&mut self) {
        let (a, b) = Self::make_bind0(
            &self.device,
            &self.bgl0,
            &self.bgl0_shadow,
            &self.globals_buf,
            &self.instance_buf,
            &self.visible_buf,
            &self.shadow_view,
            &self.shadow_sampler,
            &self.light_bufs,
            &self.cascade_buf,
            &self.sky_gpu,
        );
        self.bind0 = a;
        self.bind0_shadow = b;
        self.bind0_t = None; // rebuilt lazily (needs the depth view)
    }

    /// 1x1 texture of one colour (clear pass), not registered as a public texture.
    fn create_solid(&self, fmt: GpuTextureFormat, c: (f64, f64, f64, f64), label: &str) -> Result<GpuTextureView, String> {
        let desc = GpuTextureDescriptor::new(fmt, &nums(&[1, 1]), gpu_texture_usage::TEXTURE_BINDING | gpu_texture_usage::RENDER_ATTACHMENT);
        desc.set_label(label);
        let tex = self.device.create_texture(&desc).map_err(js_err)?;
        let view = tex.create_view().map_err(js_err)?;
        let enc = self.device.create_command_encoder();
        let att = GpuRenderPassColorAttachment::new_with_gpu_texture_view(GpuLoadOp::Clear, GpuStoreOp::Store, &view);
        att.set_clear_value_gpu_color_dict(&GpuColorDict::new(c.3, c.2, c.1, c.0));
        let pass = enc.begin_render_pass(&GpuRenderPassDescriptor::new(&[JsNullable::wrap(att)])).map_err(js_err)?;
        pass.end();
        self.queue.submit(&[enc.finish()]);
        Ok(view)
    }

    /// 1x1 white texture, filled by a clear pass (no texel upload API needed).
    fn create_white_texture(&mut self) -> Result<(), String> {
        let desc = GpuTextureDescriptor::new(
            GpuTextureFormat::Rgba8unorm,
            &nums(&[1, 1]),
            gpu_texture_usage::TEXTURE_BINDING | gpu_texture_usage::RENDER_ATTACHMENT,
        );
        let tex = self.device.create_texture(&desc).map_err(js_err)?;
        let view = tex.create_view().map_err(js_err)?;
        let enc = self.device.create_command_encoder();
        let att = GpuRenderPassColorAttachment::new_with_gpu_texture_view(
            GpuLoadOp::Clear,
            GpuStoreOp::Store,
            &view,
        );
        att.set_clear_value_gpu_color_dict(&GpuColorDict::new(1.0, 1.0, 1.0, 1.0));
        let pass = enc
            .begin_render_pass(&GpuRenderPassDescriptor::new(&[JsNullable::wrap(att)]))
            .map_err(js_err)?;
        pass.end();
        self.queue.submit(&[enc.finish()]);
        self.push_texture_view(
            &view,
            TexInfo {
                tex: Some(tex),
                label: "white".into(),
                width: 1,
                height: 1,
                mips: 1,
                uploads: 1,
                linear: true,
            },
        );
        Ok(())
    }

    fn push_texture_view(&mut self, view: &GpuTextureView, info: TexInfo) -> TextureId {
        self.tex_views.push(view.clone());
        self.tex_objects.push(info);
        // Public ids are 0-based and exclude the internal white texture.
        TextureId((self.tex_views.len() as u32).saturating_sub(2))
    }

    /// Bind group for a (base, normal, height) combination of internal texture indices.
    fn material_group(&mut self, key: (u32, u32, u32)) -> GpuBindGroup {
        if let Some(g) = self.mat_groups.get(&key) {
            return g.clone();
        }
        let view = |i: u32| self.tex_views.get(i as usize).unwrap_or(&self.tex_views[0]).clone();
        let base = view(key.0);
        let normal = if key.1 == u32::MAX { self.flat_normal.clone().unwrap_or_else(|| view(0)) } else { view(key.1) };
        let height = if key.2 == u32::MAX { view(0) } else { view(key.2) };
        let g = self.device.create_bind_group(&GpuBindGroupDescriptor::new(
            &[
                GpuBindGroupEntry::new_with_gpu_texture_view(0, &base),
                GpuBindGroupEntry::new(1, &self.color_sampler),
                GpuBindGroupEntry::new_with_gpu_texture_view(2, &normal),
                GpuBindGroupEntry::new_with_gpu_texture_view(3, &height),
            ],
            &self.bgl_mat,
        ));
        self.mat_groups.insert(key, g.clone());
        g
    }

    /// Creates an empty sRGB color texture with a full mip chain (fill it with [`Self::update_texture`]).
    pub fn create_texture(&mut self, w: u32, h: u32, label: &str) -> Result<TextureId, String> {
        self.create_texture_fmt(w, h, label, false)
    }

    /// Like [`Self::create_texture`]; `linear` = data texture (normal/height maps, no sRGB decode).
    pub fn create_texture_fmt(&mut self, w: u32, h: u32, label: &str, linear: bool) -> Result<TextureId, String> {
        let (w, h) = (w.max(1), h.max(1));
        let mips = 32 - w.max(h).leading_zeros();
        let desc = GpuTextureDescriptor::new(
            if linear { GpuTextureFormat::Rgba8unorm } else { GpuTextureFormat::Rgba8unormSrgb },
            &nums(&[w, h]),
            gpu_texture_usage::TEXTURE_BINDING
                | gpu_texture_usage::COPY_DST
                | gpu_texture_usage::RENDER_ATTACHMENT,
        );
        desc.set_label(label);
        desc.set_mip_level_count(mips);
        let tex = self.device.create_texture(&desc).map_err(js_err)?;
        let view = tex.create_view().map_err(js_err)?;
        Ok(self.push_texture_view(
            &view,
            TexInfo {
                tex: Some(tex),
                label: label.into(),
                width: w,
                height: h,
                mips,
                uploads: 0,
                linear,
            },
        ))
    }

    /// Replaces mip 0 of `id` with `bmp` (must match the texture size) and regenerates the mips.
    pub fn update_texture(&mut self, id: TextureId, bmp: &ImageBitmap) -> Result<(), String> {
        let info = self
            .tex_objects
            .get_mut(id.0 as usize + 1)
            .ok_or("unknown texture")?;
        let tex = info.tex.clone().ok_or("texture has no GPU object")?;
        let (w, h) = (bmp.width().min(info.width), bmp.height().min(info.height));
        if self.external_copy_ok {
            let src = GpuCopyExternalImageSourceInfo::new(bmp);
            let dst = GpuCopyExternalImageDestInfo::new(&tex);
            self.queue
                .copy_external_image_to_texture_with_u32_sequence(&src, &dst, &nums(&[w, h]))
                .map_err(js_err)?;
        } else {
            let px = bitmap_pixels(bmp, w, h)?;
            let dst = GpuTexelCopyTextureInfo::new(&tex);
            let layout = GpuTexelCopyBufferLayout::new();
            layout.set_bytes_per_row(w * 4);
            layout.set_rows_per_image(h);
            self.queue
                .write_texture_with_u8_slice_and_u32_sequence(&dst, &px, &layout, &nums(&[w, h]))
                .map_err(js_err)?;
        }
        info.uploads += 1;
        let (mips, linear) = (info.mips, info.linear);
        self.generate_mips(&tex, mips, linear)
    }

    /// Downsamples level i-1 into level i for every mip (render passes, linear filter).
    pub(crate) fn generate_mips(&self, tex: &GpuTexture, mips: u32, linear: bool) -> Result<(), String> {
        if mips <= 1 {
            return Ok(());
        }
        let enc = self.device.create_command_encoder();
        let level_view = |level: u32| {
            let d = GpuTextureViewDescriptor::new();
            d.set_base_mip_level(level);
            d.set_mip_level_count(1);
            tex.create_view_with_descriptor(&d).map_err(js_err)
        };
        for level in 1..mips {
            let src = level_view(level - 1)?;
            let dst = level_view(level)?;
            let bg = self.device.create_bind_group(&GpuBindGroupDescriptor::new(
                &[
                    GpuBindGroupEntry::new_with_gpu_texture_view(0, &src),
                    GpuBindGroupEntry::new(1, &self.mip_sampler),
                ],
                &self.bgl1,
            ));
            let att = GpuRenderPassColorAttachment::new_with_gpu_texture_view(
                GpuLoadOp::Clear,
                GpuStoreOp::Store,
                &dst,
            );
            let pass = enc
                .begin_render_pass(&GpuRenderPassDescriptor::new(&[JsNullable::wrap(att)]))
                .map_err(js_err)?;
            pass.set_pipeline(if linear { &self.mip_pipeline_linear } else { &self.mip_pipeline });
            pass.set_bind_group(0, Some(&bg));
            pass.draw(3);
            pass.end();
        }
        self.queue.submit(&[enc.finish()]);
        Ok(())
    }

    /// Uploads a decoded `ImageBitmap` (from `createImageBitmap`) as an sRGB color texture with mips.
    pub fn add_texture_bitmap(
        &mut self,
        bmp: &ImageBitmap,
        label: &str,
    ) -> Result<TextureId, String> {
        let id = self.create_texture(bmp.width(), bmp.height(), label)?;
        self.update_texture(id, bmp)?;
        Ok(id)
    }

    /// Uploads raw RGBA8 sRGB pixels (`w * h * 4` bytes, top-left first) and builds mips.
    pub fn add_texture_rgba(&mut self, w: u32, h: u32, data: &[u8], label: &str) -> Result<TextureId, String> {
        self.add_texture_rgba_fmt(w, h, data, label, false)
    }

    /// Uploads raw RGBA8 *linear* pixels (normal / height maps) and builds mips.
    pub fn add_texture_rgba_linear(&mut self, w: u32, h: u32, data: &[u8], label: &str) -> Result<TextureId, String> {
        self.add_texture_rgba_fmt(w, h, data, label, true)
    }

    fn add_texture_rgba_fmt(&mut self, w: u32, h: u32, data: &[u8], label: &str, linear: bool) -> Result<TextureId, String> {
        if data.len() != (w * h * 4) as usize {
            return Err(format!(
                "add_texture_rgba: {} bytes for {w}x{h}",
                data.len()
            ));
        }
        let id = self.create_texture_fmt(w, h, label, linear)?;
        let info = &mut self.tex_objects[id.0 as usize + 1];
        let tex = info.tex.clone().ok_or("texture has no GPU object")?;
        info.uploads += 1;
        let mips = info.mips;
        let dst = GpuTexelCopyTextureInfo::new(&tex);
        let layout = GpuTexelCopyBufferLayout::new();
        layout.set_bytes_per_row(w * 4);
        layout.set_rows_per_image(h);
        self.queue
            .write_texture_with_u8_slice_and_u32_sequence(&dst, data, &layout, &nums(&[w, h]))
            .map_err(js_err)?;
        self.generate_mips(&tex, mips, linear)?;
        Ok(id)
    }

    /// Texture metadata (size, mips, upload count) for AI inspection.
    pub fn texture_infos(&self) -> &[TexInfo] {
        &self.tex_objects[1..]
    }

    /// Adds `data` plus automatically simplified versions (vertex clustering). `ratios` are
    /// target grid resolutions relative to LOD 0 (e.g. `[0.5, 0.25]`); switch distances are
    /// derived from the mesh size. Attach the returned [`Lod`] to the entity next to its `MeshRenderer`.
    pub fn add_mesh_with_lods(
        &mut self,
        name: &str,
        data: &MeshData,
        ratios: &[f32],
    ) -> (MeshId, Lod) {
        let base = self.add_mesh(name, data);
        let (_, radius) = data.bounds();
        let mut meshes = vec![base];
        // Vertex clustering visibly deforms small detailed models (faces, caps), so the first
        // switch happens late: at 40x the bounding radius (a 0.4 m head keeps full detail to 16 m).
        let mut distances = vec![radius.max(0.25) * AUTO_LOD_FACTOR];
        for (i, r) in ratios.iter().enumerate() {
            let cells = (32.0 * r).round().max(2.0) as u32;
            let simple = data.simplify_cluster(cells);
            if simple.indices.is_empty() || simple.indices.len() >= data.indices.len() {
                continue;
            }
            meshes.push(self.add_mesh(&format!("{name}#lod{}", i + 1), &simple));
            distances.push(radius.max(0.25) * AUTO_LOD_FACTOR * 2f32.powi(i as i32 + 1));
        }
        distances.pop(); // last level has no upper bound
        (
            base,
            Lod {
                meshes,
                distances,
                cull_beyond: false,
            },
        )
    }

    pub fn add_mesh(&mut self, name: &str, data: &MeshData) -> MeshId {
        let vbytes: &[u8] = bytemuck::cast_slice(&data.vertices);
        let ibytes: &[u8] = bytemuck::cast_slice(&data.indices);
        let mk = |bytes: &[u8], usage: u32| {
            let size = (bytes.len().max(4) as u32 + 3) & !3;
            let buf = self
                .device
                .create_buffer(&GpuBufferDescriptor::new(
                    size,
                    usage | gpu_buffer_usage::COPY_DST,
                ))
                .expect("create_buffer");
            let mut padded = bytes.to_vec();
            padded.resize(size as usize, 0);
            self.queue
                .write_buffer_with_u32_and_u8_slice(&buf, 0, &padded)
                .expect("write_buffer");
            buf
        };
        let vb = mk(vbytes, gpu_buffer_usage::VERTEX);
        let ib = mk(ibytes, gpu_buffer_usage::INDEX);
        vb.set_label(name);
        let (c, r) = data.bounds();
        let gm = GpuMesh {
            name: name.to_string(),
            vb,
            ib,
            index_count: data.indices.len() as u32,
            vertex_count: data.vertices.len() as u32,
            bounds_center: c,
            bounds_radius: r,
            cpu: (data.indices.len() <= 60_000).then(|| std::rc::Rc::new((data.vertices.iter().map(|v| v.pos).collect(), data.indices.clone()))),
            data: (data.indices.len() <= 60_000).then(|| std::rc::Rc::new(data.clone())),
            version: 0,
        };
        if let Some(slot) = self.free_meshes.pop() {
            self.meshes[slot as usize] = gm;
            return MeshId(slot);
        }
        self.meshes.push(gm);
        MeshId(self.meshes.len() as u32 - 1)
    }

    /// Frees a mesh's GPU buffers; the id is reused by a later `add_mesh`. Nothing may still
    /// reference it (despawn its entities first).
    pub fn remove_mesh(&mut self, id: MeshId) {
        let Some(m) = self.meshes.get_mut(id.0 as usize) else { return };
        if m.index_count == 0 && m.vertex_count == 0 {
            return; // already free
        }
        m.vb.destroy();
        m.ib.destroy();
        m.index_count = 0;
        m.vertex_count = 0;
        m.cpu = None;
        m.data = None;
        m.name = "(free)".into();
        self.free_meshes.push(id.0);
    }

    /// Drops frame-to-frame history (Hi-Z occlusion) after a discontinuity such as an origin shift.
    pub fn invalidate_history(&mut self) {
        if let Some(c) = self.cull.as_mut() {
            c.hiz_valid = false;
        }
    }

    /// GPU grass settings (radius, spacing, height, colours, wind, splat layer).
    pub fn grass_settings(&mut self) -> &mut crate::vegetation::GrassSettings {
        &mut self.grass.settings
    }

    /// Texture view of a public texture id (internal: grass splat input).
    pub(crate) fn texture_view(&self, id: TextureId) -> Option<GpuTextureView> {
        self.tex_views.get(id.0 as usize + 1).cloned()
    }

    /// Live (non-freed) mesh count.
    pub fn mesh_count(&self) -> usize {
        self.meshes.len() - self.free_meshes.len()
    }

    /// Replaces mip 0 of an RGBA texture created with `add_texture_rgba(_linear)` and regenerates mips.
    pub fn write_texture_rgba(&mut self, id: TextureId, w: u32, h: u32, data: &[u8]) -> Result<(), String> {
        let info = self.tex_objects.get_mut(id.0 as usize + 1).ok_or("no such texture")?;
        if info.width != w || info.height != h || data.len() != (w * h * 4) as usize {
            return Err(format!("write_texture_rgba: {w}x{h} ({} bytes) into {}x{}", data.len(), info.width, info.height));
        }
        let tex = info.tex.clone().ok_or("texture has no GPU object")?;
        info.uploads += 1;
        let (mips, linear) = (info.mips, info.linear);
        let dst = GpuTexelCopyTextureInfo::new(&tex);
        let layout = GpuTexelCopyBufferLayout::new();
        layout.set_bytes_per_row(w * 4);
        layout.set_rows_per_image(h);
        self.queue.write_texture_with_u8_slice_and_u32_sequence(&dst, data, &layout, &nums(&[w, h])).map_err(js_err)?;
        self.generate_mips(&tex, mips, linear)
    }

    /// Creates a render texture (sRGB colour + its own HDR/bloom targets). Returns its id and the
    /// texture id to use in materials. Assign a camera with [`Self::set_render_texture_camera`].
    pub fn create_render_texture(&mut self, w: u32, h: u32, opts: crate::render_texture::RenderTextureOpts, label: &str) -> Result<(crate::render_texture::RenderTextureId, TextureId), String> {
        let (w, h) = (w.max(1), h.max(1));
        let mips = 32 - w.max(h).leading_zeros();
        let desc = GpuTextureDescriptor::new(
            GpuTextureFormat::Rgba8unormSrgb,
            &nums(&[w, h]),
            gpu_texture_usage::TEXTURE_BINDING | gpu_texture_usage::RENDER_ATTACHMENT | gpu_texture_usage::COPY_SRC | gpu_texture_usage::COPY_DST,
        );
        desc.set_label(label);
        desc.set_mip_level_count(mips);
        let tex = self.device.create_texture(&desc).map_err(js_err)?;
        let full = tex.create_view().map_err(js_err)?;
        let vd = GpuTextureViewDescriptor::new();
        vd.set_base_mip_level(0);
        vd.set_mip_level_count(1);
        let view0 = tex.create_view_with_descriptor(&vd).map_err(js_err)?;
        let texture = self.push_texture_view(&full, TexInfo { tex: Some(tex.clone()), label: label.into(), width: w, height: h, mips, uploads: 0, linear: false });
        let targets = self.post.targets(&self.device, w, h, DEPTH_FORMAT, self.samples, self.settings.bloom, label)?;
        self.rtts.push(crate::render_texture::RenderTexture {
            size: (w, h),
            texture,
            gpu: tex,
            view0,
            mips,
            targets,
            camera: None,
            opts,
            pending: true,
            renders: 0,
            label: label.to_string(),
            export: Default::default(),
            exporting: Default::default(),
        });
        Ok((crate::render_texture::RenderTextureId(self.rtts.len() as u32 - 1), texture))
    }

    /// Blob URL of the last PNG export of a render texture (see `Ctx::export_render_texture`).
    pub fn render_texture_url(&self, id: crate::render_texture::RenderTextureId) -> Option<String> {
        self.rtts.get(id.0 as usize).and_then(|r| r.export.borrow().clone())
    }

    /// Replaces a mesh's vertices (same count; skinning, morph targets, procedural meshes) and
    /// refreshes its bounds.
    pub fn update_mesh_vertices(&mut self, id: MeshId, vertices: &[Vertex]) {
        let Some(m) = self.meshes.get_mut(id.0 as usize) else { return };
        if vertices.len() as u32 != m.vertex_count {
            crate::log_warn!("update_mesh_vertices {}: {} vertices, mesh has {}", m.name, vertices.len(), m.vertex_count);
            return;
        }
        let _ = self.queue.write_buffer_with_u32_and_u8_slice(&m.vb, 0, bytemuck::cast_slice(vertices));
        m.version = m.version.wrapping_add(1);
        let md = MeshData { vertices: vertices.to_vec(), indices: vec![] };
        let (c, r) = md.bounds();
        m.bounds_center = c;
        m.bounds_radius = r;
        if let Some(cpu) = &m.cpu {
            m.cpu = Some(std::rc::Rc::new((vertices.iter().map(|v| v.pos).collect(), cpu.1.clone())));
        }
        if let Some(d) = &m.data {
            m.data = Some(std::rc::Rc::new(MeshData { vertices: vertices.to_vec(), indices: d.indices.clone() }));
        }
    }

    /// Index list of a mesh (from the CPU copy; None for meshes over 60k indices).
    pub fn mesh_indices(&self, id: MeshId) -> Option<Vec<u32>> {
        self.meshes.get(id.0 as usize)?.cpu.as_ref().map(|c| c.1.clone())
    }

    pub fn add_material(&mut self, m: Material) -> MaterialId {
        self.material_snap.push(m.clone());
        self.materials.push(m);
        self.material_ver.push(0);
        MaterialId(self.materials.len() as u32 - 1)
    }

    /// Number of materials (ids 0..count).
    pub fn material_count(&self) -> usize {
        self.materials.len()
    }

    pub fn material(&self, id: MaterialId) -> Option<&Material> {
        self.materials.get(id.0 as usize)
    }
    /// `gpu_scene` command: the GPU-driven scene's state and its last GPU counters.
    pub fn gpu_scene_info(&self) -> serde_json::Value {
        let mut v = self.scene.describe(&self.pool.owner);
        if let Some(sg) = &self.scene_gpu {
            let l = sg.last.borrow();
            let k = l.counters;
            v["gpu"] = serde_json::json!({
                "frustum_culled": k[0], "occluded": k[1], "visible": k[2], "shadow_instances": k[3],
                "lod_levels": [k[4], k[5], k[6], k[7]], "lod_culled": k[8],
                "triangles": k[9], "shadow_triangles": k[10],
            });
        }
        v["active"] = serde_json::json!(self.settings.gpu_culling && self.scene_gpu.is_some());
        // where the triangles are: main draw groups by members x triangles (LOD level of the group)
        let mut groups: Vec<(u64, serde_json::Value)> = self
            .scene
            .group_members()
            .into_iter()
            .filter(|g| g.3 > 0)
            .map(|(pipe, _tex, mesh, members)| {
                let m = self.meshes.get(mesh as usize);
                let tris = m.map_or(0, |m| m.index_count / 3) as u64;
                (tris * members as u64, serde_json::json!({"mesh": m.map(|m| m.name.as_str()).unwrap_or("?"), "mesh_id": mesh, "pipeline": pipe, "members": members, "tris_each": tris, "tris": tris * members as u64}))
            })
            .collect();
        groups.sort_by(|a, b| b.0.cmp(&a.0));
        v["groups_total_tris"] = serde_json::json!(groups.iter().map(|g| g.0).sum::<u64>());
        v["top_groups"] = serde_json::json!(groups.into_iter().take(20).map(|g| g.1).collect::<Vec<_>>());
        v
    }

    pub fn material_mut(&mut self, id: MaterialId) -> Option<&mut Material> {
        if (id.0 as usize) < self.materials.len() {
            self.material_touched.push(id.0);
        }
        self.materials.get_mut(id.0 as usize)
    }
    pub fn mesh(&self, id: MeshId) -> Option<&GpuMesh> {
        self.meshes.get(id.0 as usize)
    }
    pub fn counts(&self) -> (usize, usize, usize) {
        (
            self.meshes.len(),
            self.materials.len(),
            self.tex_views.len().saturating_sub(1),
        )
    }

    /// Full-resolution canvas size in device pixels (CSS size x devicePixelRatio). The scene and
    /// the canvas backing store use `scene_size_for` of it (`render_scale`).
    #[allow(clippy::misnamed_getters)]
    pub fn size(&self) -> (u32, u32) {
        self.canvas_size
    }

    /// Scene render size (canvas x `render_scale`).
    pub fn render_size(&self) -> (u32, u32) {
        self.size
    }

    /// Canvas size changed (device pixels).
    pub fn resize(&mut self, w: u32, h: u32) {
        self.canvas_size = (w.max(1), h.max(1));
        self.apply_render_scale();
    }

    /// Recreates the scene targets when the canvas size or `render_scale` changed.
    fn apply_render_scale(&mut self) {
        let (w, h) = self.scene_size_for(self.canvas_size.0, self.canvas_size.1);
        self.resize_targets(w, h);
    }

    /// Scene size for a full-resolution canvas of `cw` x `ch` device pixels at the current
    /// `render_scale`. The canvas backing store is sized to this too (app.rs `resize`): post
    /// processing and the composite run at scene resolution and the browser compositor scales the
    /// canvas to the screen, instead of a full-resolution composite pass upscaling it (4K: ~2 ms).
    pub fn scene_size_for(&self, cw: u32, ch: u32) -> (u32, u32) {
        let s = self.settings.render_scale.clamp(0.25, 1.0);
        (((cw as f32 * s).round() as u32).max(1), ((ch as f32 * s).round() as u32).max(1))
    }

    /// Adaptive resolution, called once per frame. Every change of `render_scale` reallocates the
    /// render targets (a 20-35 ms hitch at 4K), so it changes rarely and lands on a value that fits:
    /// * measures the whole-frame GPU time (`gpu_ms.frame`, includes clears/resolves) averaged over
    ///   30 frames; without timestamps frame pacing (`crate::pacing`) owns the scale;
    /// * GPU time scales with pixels, so the scale that fits is `s * sqrt(target / gpu)` with
    ///   target = 90 % of `frame_budget_ms`; it jumps there in one step (0.05 grid);
    /// * goes down when over budget, goes up only if the *predicted* time at the higher step stays
    ///   under 85 % of the budget for 3 windows in a row (no up/down oscillation);
    /// * at least 4 s between changes, except when more than 30 % over budget.
    pub fn adapt_resolution(&mut self, frame_dt: f32) {
        self.render_frames += 1;
        if !self.first_use_log.is_empty() && self.render_frames > self.first_use_frame + 1 {
            crate::log_info!(
                "first use: {} (frame took {:.1} ms, typical {:.1} ms; {})",
                self.first_use_log.join(", "),
                frame_dt * 1000.0,
                self.frame_interval_ms,
                if self.prewarmed { "prewarmed" } else { "not prewarmed: renderer.prewarm() / API prewarm" }
            );
            self.first_use_log.clear();
        }
        if frame_dt > 0.0 {
            let ms = frame_dt * 1000.0;
            self.frame_interval_ms = if self.frame_interval_ms == 0.0 { ms } else { self.frame_interval_ms * 0.95 + ms * 0.05 };
        }
        if !self.settings.auto_resolution {
            self.adapt_rendered = 0;
            self.adapt = (0.0, 0.0, 0);
            return;
        }
        let gpu = self.stats.gpu_ms.filter(|g| g.samples > 0).map(|g| if g.frame > 0.0 { g.frame } else { g.total });
        self.adapt.0 += gpu.unwrap_or(0.0);
        self.adapt.1 += frame_dt * 1000.0;
        self.adapt.2 += 1;
        if self.adapt.2 < 30 {
            return;
        }
        let n = self.adapt.2 as f32;
        let (avg_gpu, avg_frame) = (self.adapt.0 / n, self.adapt.1 / n);
        // interval between frames that were rendered (skipped frames are short rAF intervals)
        let render_interval = self.adapt.1 / std::mem::take(&mut self.adapt_rendered).max(1) as f32;
        self.adapt = (0.0, 0.0, 0);
        // The GPU cannot spend much more time per frame than one frame interval (frames would pile
        // up). Some drivers (PowerVR B-Series) return timestamps that grow without bound: after four
        // such windows they are switched off and the frame interval is used instead.
        // (four windows in a row: loading spikes - shader compiles, uploads - are not a broken driver)
        if gpu.is_some() && avg_gpu > render_interval * 3.0 + 10.0 {
            self.timing_strikes += 1;
            if self.timing_strikes >= 4 {
                self.timing = None;
                self.stats.gpu_ms = None;
                crate::log_warn!("GPU timestamps unreliable on this device (gpu frame {avg_gpu:.0} ms vs rendered-frame interval {render_interval:.0} ms): timing off, frame pacing judges the GPU by latency");
            }
            return;
        }
        self.timing_strikes = 0;
        let budget = self.settings.frame_budget_ms.max(2.0);
        let s = self.settings.render_scale.clamp(0.25, 1.0);
        let lo = self.settings.min_render_scale.clamp(0.25, 1.0);
        let now = crate::log::now_ms();
        let since = now - self.adapt_last_change;
        let snap = |x: f32| ((x / 0.05).floor() * 0.05).clamp(lo, 1.0);
        let next = match gpu {
            Some(_) => {
                let cost = avg_gpu.max(0.1);
                if cost > budget {
                    self.adapt_up_votes = 0;
                    let emergency = cost > budget * 1.3;
                    if since < 4000.0 && !emergency {
                        return;
                    }
                    snap(s * (budget * 0.9 / cost).sqrt()).min(s - 0.05).max(lo)
                } else {
                    let up = snap(s + 0.05);
                    let predicted = cost * (up / s).powi(2);
                    if up > s && predicted < budget * 0.85 {
                        self.adapt_up_votes += 1;
                    } else {
                        self.adapt_up_votes = 0;
                    }
                    if self.adapt_up_votes < 3 || since < 4000.0 {
                        return;
                    }
                    self.adapt_up_votes = 0;
                    // largest step that still fits
                    let mut best = up;
                    while best + 0.05 <= 1.0 + 1e-3 && cost * ((best + 0.05) / s).powi(2) < budget * 0.85 {
                        best += 0.05;
                    }
                    best.min(1.0)
                }
            }
            // no timestamp queries: frame pacing decides the scale (crate::pacing)
            None => return,
        };
        if (next - s).abs() > 0.004 {
            self.settings.render_scale = next;
            self.adapt_last_change = now;
            crate::log_info!("adaptive resolution: scale {:.2} -> {:.2} (gpu frame {:.1} ms, interval {:.1} ms, rendered every {:.1} ms, budget {:.1} ms)", s, next, avg_gpu, avg_frame, render_interval, budget);
        }
    }


    /// Frame pacing, once per frame after `render` (cadence decision, latency-path resolution).
    pub fn pace(&mut self) {
        let now = crate::log::now_ms();
        self.pacing.drain(now);
        if !std::mem::take(&mut self.last_drew) {
            return;
        }
        let inp = crate::pacing::Inputs {
            enabled: self.settings.auto_frame_cap,
            timestamps: self.stats.gpu_ms.filter(|g| g.samples > 0).map(|g| if g.frame > 0.0 { g.frame } else { g.total }),
            triangles: self.stats.triangles + (self.settings.gpu_slow_ms.max(0.0) * 100_000.0) as u64,
            scale: self.settings.render_scale,
            min_scale: self.settings.min_render_scale.clamp(0.25, 1.0),
            auto_resolution: self.settings.auto_resolution,
            min_fps: self.settings.pacing_min_fps,
            hold_fps: self.settings.pacing_hold_fps,
        };
        self.log_gpu_spike(now);
        if let Some(next) = self.pacing.frame(now, inp) {
            self.settings.render_scale = next;
            self.adapt_last_change = now;
        }
        self.stats.pacing = self.pacing.stats.clone();
        self.stats.gpu_spikes = self.spike_count;
    }

    /// A GPU frame far above the typical one: log what it contained (passes, load, shadow re-renders,
    /// particles, lights, pipelines still compiling), so the cause of pacing drops can be pinned.
    fn log_gpu_spike(&mut self, now: f64) {
        let Some(g) = self.stats.gpu_ms.filter(|g| g.samples > self.spike_seen) else { return };
        self.spike_seen = g.samples;
        let pass = |i: usize| (g.timeline[i][1] - g.timeline[i][0]).max(0.0);
        let raw = g.timeline.iter().map(|t| t[1]).fold(0.0f32, f32::max);
        let typ = self.spike_avg;
        self.spike_avg = if typ <= 0.0 { raw } else { typ * 0.95 + raw * 0.05 };
        let slot = self.pacing.interval() as f32 * self.pacing.vsync_ms;
        if typ <= 0.0 || raw <= typ * 1.4 || raw <= slot {
            return;
        }
        self.spike_count += 1;
        if now - self.spike_logged < 2000.0 {
            return;
        }
        self.spike_logged = now;
        let st = &self.stats;
        crate::log_info!(
            "gpu spike: {raw:.1} ms (typical {typ:.1}, slot {slot:.1}) - shadow {:.1} opaque {:.1} blend {:.1} post {:.1} other {:.1} ms; {}k triangles, {} draws, shadow passes {} (static {}), {} particles, {} lights visible, {} blobs, {} pipelines pending, {} spikes so far",
            pass(1), pass(2), pass(3), pass(5) + pass(8),
            (raw - pass(1) - pass(2) - pass(3) - pass(5) - pass(8)).max(0.0),
            st.triangles / 1000, st.draw_calls, st.shadow_passes_rendered, st.shadow_static_rendered,
            st.particles, st.lights.visible, st.blob_shadows, self.pipelines_pending(), self.spike_count
        );
    }

    /// gpu_slow test pass: a compute loop whose iteration count is calibrated to `ms` with the (possibly
    /// hidden) timestamps; without timestamps the count stays at a rough guess.
    fn encode_slow(&mut self, encoder: &GpuCommandEncoder, ms: f32) -> Result<(), String> {
        if self.slow.is_none() {
            let src = "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\n@group(0) @binding(1) var<uniform> p: vec4<u32>;\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {\n  var x = id.x * 747796405u + 2891336453u;\n  for (var i = 0u; i < p.x; i++) { x = x * 1664525u + 1013904223u; x = x ^ (x >> 13u); }\n  if (x == p.y) { out[id.x & 63u] = x; }\n}\n";
            let m = self.device.create_shader_module(&GpuShaderModuleDescriptor::new(src));
            let stage = GpuProgrammableStage::new(&m);
            stage.set_entry_point("main");
            let auto = JsValue::from_str("auto");
            let d = GpuComputePipelineDescriptor::new(wasm_bindgen::JsCast::unchecked_ref::<GpuPipelineLayout>(&auto), &stage);
            d.set_label("gpu-slow");
            let pipe = self.device.create_compute_pipeline(&d);
            let out = self.device.create_buffer(&GpuBufferDescriptor::new(256, gpu_buffer_usage::STORAGE)).map_err(js_err)?;
            let params = self.device.create_buffer(&GpuBufferDescriptor::new(16, gpu_buffer_usage::UNIFORM | gpu_buffer_usage::COPY_DST)).map_err(js_err)?;
            let bg = self.device.create_bind_group(&GpuBindGroupDescriptor::new(
                &[GpuBindGroupEntry::new_with_gpu_buffer_binding(0, &GpuBufferBinding::new(&out)), GpuBindGroupEntry::new_with_gpu_buffer_binding(1, &GpuBufferBinding::new(&params))],
                &pipe.get_bind_group_layout(0),
            ));
            self.slow = Some((pipe, bg, params, 300.0 * ms.max(0.1), 0));
        }
        // calibrate: iterations follow target / measured
        let (measured, samples) = self.timing.as_ref().map(|t| (t.last.borrow().slow, t.last.borrow().samples)).unwrap_or((0.0, 0));
        let (_, _, params, iters, at) = self.slow.as_mut().unwrap();
        // the measurement is smoothed over ~5 samples: correct only once it caught up with the last change
        if measured > 0.05 && samples >= *at + 6 {
            *at = samples;
            *iters = (*iters * (ms / measured).clamp(0.25, 4.0)).clamp(10.0, 5.0e6);
        }
        let p = [*iters as u32, 0xdead_beef, 0, 0];
        self.queue.write_buffer_with_u32_and_u8_slice(params, 0, bytemuck::cast_slice(&p)).map_err(js_err)?;
        let desc = GpuComputePassDescriptor::new();
        desc.set_label("gpu-slow");
        if let Some(w) = self.timing.as_mut().and_then(|t| t.compute_writes(crate::gpu_timing::SLOW)) {
            desc.set_timestamp_writes(&w);
        }
        let pass = encoder.begin_compute_pass_with_descriptor(&desc);
        let (pipe, bg) = (&self.slow.as_ref().unwrap().0, &self.slow.as_ref().unwrap().1);
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, Some(bg));
        pass.dispatch_workgroups(256);
        pass.end();
        Ok(())
    }

    fn resize_targets(&mut self, w: u32, h: u32) {
        if self.size == (w, h) && self.msaa_view.is_some() {
            return;
        }
        self.size = (w, h);
        match self.post.targets(&self.device, w, h, DEPTH_FORMAT, self.samples, self.settings.bloom, "canvas") {
            Ok(t) => {
                self.msaa_view = Some(t.msaa.clone());
                self.depth_view = Some(t.depth.clone());
                self.targets = Some(t);
            }
            Err(e) => crate::log_error!("render targets {w}x{h}: {e}"),
        }
        self.bind0_t = None;
        if let (Some(c), Some(d)) = (&mut self.cull, &self.depth_view) {
            if let Err(e) = c.resize(&self.device, w, h, d) {
                crate::log_warn!("hi-z resize: {e}");
            }
        }
    }

    /// Grows the record buffer (`records` slots) and the id buffer (`ids` entries).
    fn ensure_instance_capacity(&mut self, records: u32, ids: u32) -> Result<(), String> {
        if records <= self.instance_cap && ids <= self.ids_cap {
            return Ok(());
        }
        let grow = |mut cap: u32, n: u32| {
            while cap < n {
                cap *= 2;
            }
            cap
        };
        if records > self.instance_cap {
            let cap = grow(self.instance_cap, records);
            self.instance_buf = Self::make_instance_buffer(&self.device, cap)?;
            self.instance_cap = cap;
            self.pool.upload_all = true;
        }
        if ids > self.ids_cap {
            let cap = grow(self.ids_cap, ids);
            self.visible_buf = Self::make_visible_buffer(&self.device, cap)?;
            self.ids_cap = cap;
            self.ids_uploaded.clear();
            self.ids_gen += 1;
        }
        self.rebuild_bind0();
        Ok(())
    }

    /// Camera (view, proj, position) of the main camera (`scene::main_camera`).
    /// Positions that bend `Material::bend` geometry and GPU grass away from them this frame
    /// (characters, a rolling ball): (world position, radius m). At most [`MAX_PUSHERS`]; the list
    /// stays until set again, so call it every frame with the current positions (empty = none).
    /// Sun shadow maps are rendered (shadows on and not the blob-only mode).
    fn map_shadows(&self) -> bool {
        self.settings.shadows && self.settings.shadow_mode != ShadowMode::Blob
    }

    pub fn set_pushers(&mut self, pushers: &[(Vec3, f32)]) {
        self.push_count = pushers.len().min(MAX_PUSHERS) as u32;
        for (i, (p, r)) in pushers.iter().take(MAX_PUSHERS).enumerate() {
            self.pushers[i] = [p.x, p.y, p.z, r.max(0.01)];
        }
    }

    /// Current pushers (position, radius).
    pub fn pushers(&self) -> Vec<(Vec3, f32)> {
        self.pushers[..self.push_count as usize].iter().map(|p| (Vec3::new(p[0], p[1], p[2]), p[3])).collect()
    }

    pub fn camera_matrices(&self, world: &World) -> Option<(Mat4, Mat4, Vec3)> {
        let aspect = self.size.0 as f32 / self.size.1.max(1) as f32;
        let e = crate::scene::main_camera(world)?;
        let c = *world.get::<&Camera>(e).ok()?;
        let g = *world.get::<&GlobalTransform>(e).ok()?;
        Some((c, g))
            .map(|(c, g)| {
                let view = (Mat4::from_translation(self.settings.camera_jitter) * g.0).inverse();
                let proj = Mat4::perspective_rh(c.fov_y_deg.to_radians(), aspect, c.near * (1.0 + self.settings.depth_jitter), c.far);
                (view, proj, g.translation())
            })
    }

    /// (view, proj, camera position, near, far, layer mask) of the main camera or a render texture's.
    fn view_setup(&self, world: &World, rtt: Option<usize>) -> Option<(Mat4, Mat4, Vec3, f32, f32, u32)> {
        let (cam, aspect) = match rtt {
            None => {
                let e = crate::scene::main_camera(world)?;
                (e, self.size.0 as f32 / self.size.1.max(1) as f32)
            }
            Some(i) => {
                let rt = &self.rtts[i];
                (rt.camera?, rt.size.0 as f32 / rt.size.1.max(1) as f32)
            }
        };
        let c = *world.get::<&Camera>(cam).ok()?;
        let g = world.get::<&GlobalTransform>(cam).ok()?.0;
        let near = c.near * (1.0 + self.settings.depth_jitter);
        let view = (Mat4::from_translation(self.settings.camera_jitter) * g).inverse();
        let proj = Mat4::perspective_rh(c.fov_y_deg.to_radians(), aspect, near, c.far);
        Some((view, proj, g.w_axis.truncate(), c.near, c.far, c.layers))
    }

    /// Seconds for shader animation; stops while `settings.freeze_time` is set.
    fn shader_time(&mut self) -> f32 {
        let now = ((crate::log::now_ms() - self.start_ms) / 1000.0) as f32;
        if self.settings.freeze_time {
            *self.frozen_time.get_or_insert(now)
        } else {
            self.frozen_time = None;
            now
        }
    }

    /// Renders due render textures, then the main view to the canvas.
    pub fn render(&mut self, world: &World) -> Result<(), String> {
        // Back-pressure (crate::pacing): no new frame while the GPU is more than
        // `max_frames_in_flight - 1` frame slots behind (Chrome's late resolve is learned and subtracted).
        let now = crate::log::now_ms();
        self.pacing.drain(now);
        if self.pacing.should_skip(now, self.settings.max_frames_in_flight) {
            let since = *self.skip_since.get_or_insert(now);
            if now - since < 1000.0 {
                self.last_drew = false;
                self.stats.pacing = self.pacing.stats.clone();
                self.stats.gpu_spikes = self.spike_count;
                return Ok(());
            }
            // a GPU promise that never resolves: forget it and render again
            self.pacing.forget_pending();
        }
        self.skip_since = None;
        self.adapt_rendered += 1;
        self.install_pipelines();
        self.sync_sampler();
        let spec = LeanSpec::from_settings(&self.settings);
        if self.lean_set.is_some() && spec != self.pbr_build.lean {
            // specialised for other settings: its pixels would be wrong, the full set draws until the new one is ready
            crate::log_info!("pbr_lean: settings changed ({}), rebuilding the lean set", spec.describe());
            self.lean_set = None;
            self.lean_pending = 0;
            self.lean_failed = 0;
        }
        if (self.settings.pbr_lean || self.settings.pbr_auto_lean) && self.lean_set.is_none() {
            self.lean_gen += 1;
            self.pbr_build.lean = spec;
            let module = self.device.create_shader_module(&GpuShaderModuleDescriptor::new(&self.pbr_src));
            module.set_label("pbr-lean");
            crate::debug::report_shader_errors(&module, "pbr.wgsl (lean)");
            let set = self.start_pbr_set(&module, "pbr-lean", None, LEAN_SET as usize, self.lean_gen);
            self.lean_set = Some(set);
            self.lean_pending = PBR_SLOTS.len() as u8;
            crate::log_info!("pbr_lean: compiling {} lean pipelines (async; {})", PBR_SLOTS.len(), spec.describe());
        }
        let flags = (self.settings.solid_fade, self.settings.day_cycle);
        if (flags.0 && !self.warm_flags.0) || (flags.1 && !self.warm_flags.1) {
            self.prewarm_pending = true;
        }
        self.warm_flags = flags;
        if self.prewarm_pending {
            let s = &self.settings;
            if s.day_cycle && s.shadow_step_deg > 0.0 && s.shadow_fade_ms > 0.0 && s.shadows && s.shadow_mode != ShadowMode::Blob {
                self.ensure_two_shadow_sets();
            }
        }
        self.apply_render_scale();
        for i in 0..self.rtts.len() {
            if !self.rtts[i].due() {
                continue;
            }
            let saved = self.settings.clone();
            self.rtts[i].apply(&mut self.settings);
            let r = self.render_view(world, Some(i));
            self.settings = saved;
            match r {
                Ok(()) => {
                    let rt = &mut self.rtts[i];
                    rt.renders += 1;
                    rt.pending = false;
                    if rt.mips > 1 {
                        let gpu = rt.gpu.clone();
                        let mips = rt.mips;
                        if let Err(e) = self.generate_mips(&gpu, mips, false) {
                            crate::log_warn!("render texture mips: {e}");
                        }
                    }
                }
                Err(e) => {
                    crate::log_error!("render texture {}: {e}", self.rtts[i].label);
                    self.rtts[i].pending = false;
                }
            }
        }
        let r = self.render_view(world, None);
        self.report_late_pipelines();
        r
    }

    /// One view: the main camera into the canvas (`rtt` None) or a render texture's camera into it.
    fn render_view(&mut self, world: &World, rtt: Option<usize>) -> Result<(), String> {
        let main = rtt.is_none();
        let (msaa, depth, hdr_view, scene_color) = match rtt {
            None => match (self.msaa_view.clone(), self.depth_view.clone(), self.targets.as_ref()) {
                (Some(m), Some(d), Some(t)) => (m, d, t.hdr_view.clone(), t.scene_color.clone()),
                _ => return Ok(()),
            },
            Some(i) => {
                let t = &self.rtts[i].targets;
                (t.msaa.clone(), t.depth.clone(), t.hdr_view.clone(), t.scene_color.clone())
            }
        };
        let Some((view, proj, cam_pos, near, far, layers)) = self.view_setup(world, rtt) else {
            return if main { Err("no entity with Camera + Transform in the world".into()) } else { Ok(()) };
        };
        let view_proj = proj * view;
        if main {
            self.last_view_proj = view_proj;
        }
        let cam_fwd = -view.inverse().z_axis.truncate();

        // --- Shadow direction: follows the light in steps (a rotating light re-snaps the texel grid
        // every frame = shimmering edges); each step cross-fades from the previous direction
        let light = self.settings.sun_dir.normalize_or(Vec3::NEG_Y);
        let now = crate::log::now_ms();
        let fade_ms = self.settings.shadow_fade_ms.max(0.0) as f64;
        if main {
            let step = self.settings.shadow_step_deg.max(0.0).to_radians();
            match self.shadow_dir {
                Some(d) if step > 0.0 => {
                    let ang = d.dot(light).clamp(-1.0, 1.0).acos();
                    if ang > 10f32.to_radians() {
                        // a jump (sun set by hand, teleported time): no fade
                        self.shadow_dir = Some(light);
                        self.shadow_fade = None;
                    } else if ang >= step {
                        self.shadow_step_count += 1;
                        if fade_ms > 0.0 && self.ensure_two_shadow_sets() {
                            self.shadow_fade = Some((d, now));
                            self.shadow_cur_set ^= 1;
                            self.shadow_step_frame = self.shadow_frame + 1;
                        }
                        self.shadow_dir = Some(light);
                    }
                }
                _ => {
                    self.shadow_dir = Some(light);
                    self.shadow_fade = None;
                }
            }
            if self.shadow_fade.is_some_and(|(_, t0)| now - t0 >= fade_ms) {
                self.shadow_fade = None;
            }
        }
        let shadow_dir = self.shadow_dir.unwrap_or(light);
        let fading = self.shadow_fade.filter(|_| self.shadow_sets >= 2);
        let prev_weight = fading.map(|(_, t0)| (1.0 - (now - t0) / fade_ms.max(1.0)).clamp(0.0, 1.0) as f32).unwrap_or(0.0);
        let cur_set = if self.shadow_sets >= 2 { self.shadow_cur_set } else { 0 };

        // --- Shadow cascades: bounding sphere per view-depth slice (rotation-stable), texel-snapped
        let want_size = self.settings.shadow_map_size.clamp(512, 4096).next_power_of_two().min(4096);
        if main && want_size != self.shadow_size {
            match Self::make_shadow_maps(&self.device, want_size, self.shadow_sets.max(1)) {
                Ok((_, view, layers)) => {
                    crate::log_info!("shadow maps: {} -> {want_size} px", self.shadow_size);
                    self.shadow_size = want_size;
                    self.shadow_view = view;
                    self.shadow_layers = layers;
                    self.static_shadow.clear();
                    self.invalidate_shadow_cache();
                    self.rebuild_bind0();
                }
                Err(e) => {
                    crate::log_warn!("shadow maps at {want_size} px: {e} (keeping {})", self.shadow_size);
                    self.settings.shadow_map_size = self.shadow_size;
                }
            }
        }
        if main && self.shadow_mode_seen != (self.settings.shadow_mode, self.map_shadows()) {
            // the layers hold another mode's content (or none: no shadow passes while maps are off)
            self.shadow_mode_seen = (self.settings.shadow_mode, self.map_shadows());
            self.invalidate_shadow_cache();
        }
        let s = &self.settings;
        let baked = s.shadow_mode == ShadowMode::Baked;
        // baked: one map over the whole shadow range (static casters only, see below)
        let n_casc = if baked { 1 } else { s.shadow_cascades.clamp(1, MAX_CASCADES as u32) as usize };
        let shadow_far = s.shadow_distance.max(near * 4.0).min(far);
        let (tan_x, tan_y) = (1.0 / proj.x_axis.x, 1.0 / proj.y_axis.y);
        let inv_view = view.inverse();
        let mut splits = [0.0f32; 4];
        let mut slices = [(0.0f32, 0.0f32); MAX_CASCADES];
        for k in 0..n_casc {
            let f = (k + 1) as f32 / n_casc as f32;
            let lin = near + (shadow_far - near) * f;
            let log = near * (shadow_far / near).powf(f);
            let z1 = lin + (log - lin) * s.shadow_split_lambda;
            slices[k] = (if k == 0 { near } else { splits[k - 1] }, z1);
            splits[k] = z1;
        }
        let cache_on = self.settings.shadow_cache && main;
        // static shadow cache (GPU-driven path): cascade 0 gets the margin too, so its matrix (and
        // with it the static copy) survives small camera moves; dynamic casters are redrawn on top
        let split_on = cache_on
            && self.map_shadows()
            && (self.settings.shadow_static_cache || baked)
            && self.settings.gpu_culling
            && self.cull.is_some()
            && self.scene_gpu.is_some();
        let shadow_margin = self.settings.shadow_margin.clamp(0.0, 1.0);
        let shadow_size = self.shadow_size as f32;
        // (matrices, texel sizes, (light view, half size, depth range) per cascade for caster culling)
        let fit = |dir: Vec3| {
            let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
            let rot = Mat4::look_at_rh(Vec3::ZERO, dir, up);
            let mut mats = [Mat4::IDENTITY; MAX_CASCADES];
            let mut texels = [0.0f32; 4];
            let mut boxes: Vec<(Mat4, f32, f32)> = vec![];
            // (snapped centre, fitted radius, radius the slice needs)
            let mut spheres = [(Vec3::ZERO, 0.0f32, 0.0f32); MAX_CASCADES];
            for k in 0..n_casc {
                let (z0, z1) = slices[k];
                let mut center = Vec3::ZERO;
                let mut corners = [Vec3::ZERO; 8];
                for (ci, c) in corners.iter_mut().enumerate() {
                    let z = if ci < 4 { z0 } else { z1 };
                    let sx = if ci & 1 == 0 { -1.0 } else { 1.0 };
                    let sy = if ci & 2 == 0 { -1.0 } else { 1.0 };
                    *c = inv_view.transform_point3(Vec3::new(sx * tan_x * z, sy * tan_y * z, -z));
                    center += *c / 8.0;
                }
                let need = corners.iter().map(|c| c.distance(center)).fold(0.0f32, f32::max);
                // cascade 0 with the static cache: a wider margin, so walking re-fits it (and re-renders
                // its static copy) less often
                let margin = if baked && split_on {
                    1.0 + self.settings.shadow_bake_margin.clamp(0.0, 4.0)
                } else if k == 0 && split_on { 1.0 + (shadow_margin * 2.0).min(0.25) } else if k > 0 && cache_on { 1.0 + shadow_margin } else { 1.0 };
                let r = (need * margin * 16.0).ceil() / 16.0;
                let texel = 2.0 * r / shadow_size;
                let mut c_ls = rot.transform_point3(center);
                c_ls.x = (c_ls.x / texel).floor() * texel;
                c_ls.y = (c_ls.y / texel).floor() * texel;
                // along the light too (only shifts depth values): tiny camera motion keeps the
                // cascade matrix bit-identical
                c_ls.z = (c_ls.z / 0.5).floor() * 0.5;
                let center = rot.inverse().transform_point3(c_ls);
                let back = r + 120.0; // casters up to 120 m beyond the slice towards the sun
                let lv = Mat4::look_at_rh(center - dir * back, center, up);
                let lp = Mat4::orthographic_rh(-r, r, -r, r, 0.0, back + r);
                mats[k] = lp * lv;
                texels[k] = texel;
                boxes.push((lv, r, back + r));
                spheres[k] = (center, r, need);
            }
            (mats, texels, boxes, spheres)
        };
        let (mut cascade_mats, mut texels, mut cascade_boxes, spheres) = fit(shadow_dir);
        // per virtual pass: (direction, sphere)
        let mut pass_fit: Vec<(Vec3, (Vec3, f32, f32))> = (0..n_casc).map(|k| (shadow_dir, spheres[k])).collect();
        let mut cascades = [[[0.0f32; 4]; 4]; MAX_CASCADES];
        for k in 0..MAX_CASCADES {
            cascades[k] = cascade_mats[k].to_cols_array_2d();
        }
        let mut cascades_prev = cascades;
        // virtual shadow passes: (cascade slot in cascade_buf / bind0_shadow, array layer)
        let mut shadow_passes: Vec<(usize, u32)> = (0..n_casc).map(|k| (k, cur_set * MAX_CASCADES as u32 + k as u32)).collect();
        let mut cascade_data = vec![0u8; CASCADE_SLOT as usize * 2 * MAX_CASCADES];
        // matrix per virtual pass (current set, then the previous direction's set while fading)
        let mut pass_mats: Vec<Mat4> = cascade_mats[..n_casc].to_vec();
        let mut prev_texels = texels;
        if let Some((prev_dir, _)) = fading {
            let (pm, pt, pboxes, psph) = fit(prev_dir);
            for k in 0..n_casc {
                shadow_passes.push((MAX_CASCADES + k, (cur_set ^ 1) * MAX_CASCADES as u32 + k as u32));
                pass_mats.push(pm[k]);
                pass_fit.push((prev_dir, psph[k]));
            }
            prev_texels = pt;
            cascade_boxes.extend(pboxes);
        }

        // --- Clustered lights -----------------------------------------------------------------
        let cluster_far = self.settings.light_cluster_far.min(far).max(near * 2.0);
        let cl = crate::lights::build(world, view, proj, &frustum_planes(&view_proj), cam_pos, near, cluster_far);
        if self.light_bufs.ensure(&self.device, cl.lights.len().max(1) as u32, cl.indices.len().max(1) as u32)? {
            self.rebuild_bind0();
        }
        if !cl.lights.is_empty() {
            self.queue.write_buffer_with_u32_and_u8_slice(&self.light_bufs.lights, 0, bytemuck::cast_slice(&cl.lights)).map_err(js_err)?;
        }
        self.queue.write_buffer_with_u32_and_u8_slice(&self.light_bufs.grid, 0, bytemuck::cast_slice(&cl.grid)).map_err(js_err)?;
        if !cl.indices.is_empty() {
            self.queue.write_buffer_with_u32_and_u8_slice(&self.light_bufs.indices, 0, bytemuck::cast_slice(&cl.indices)).map_err(js_err)?;
        }
        let n_lights = cl.lights.len();
        let light_stats = cl.stats;
        let (vw, vh) = match rtt {
            None => self.size,
            Some(i) => self.rtts[i].size,
        };
        let shader_t = self.shader_time();
        // blob shadows (baked / blob modes): the nearest MAX_BLOBS to the camera
        let mut blobs = [[0.0f32; 4]; MAX_BLOBS * 2];
        let mut blob_count = 0usize;
        if self.settings.shadow_mode != ShadowMode::Realtime && self.settings.blob_opacity > 0.0 {
            let mut list: Vec<(f32, [f32; 4], [f32; 4])> = world
                .query::<(&GlobalTransform, &crate::blob_shadow::BlobShadow)>()
                .iter()
                .filter(|(_, b)| b.radius > 0.0 && b.opacity > 0.0)
                .map(|(g, b)| {
                    let c = g.0.w_axis.truncate() + b.offset;
                    let o = (b.opacity * self.settings.blob_opacity).clamp(0.0, 1.0);
                    ((c - cam_pos).length_squared(), [c.x, c.y, c.z, b.radius], [o, b.reach.max(0.01), b.height.max(0.0), 0.0])
                })
                .collect();
            list.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (i, (_, a, b)) in list.iter().take(MAX_BLOBS).enumerate() {
                blobs[2 * i] = *a;
                blobs[2 * i + 1] = *b;
                blob_count = i + 1;
            }
        }
        let s = &self.settings;
        let mut globals = Globals {
            view_proj: view_proj.to_cols_array_2d(),
            cascades,
            camera_pos: cam_pos.extend(1.0).into(),
            sun_dir: light.extend(s.sun_intensity * s.sun_scale.max(0.0)).into(),
            sun_color: s.sun_color.extend(1.0).into(),
            sky_color: (s.sky_color * s.ambient_scale.max(0.0)).extend(1.0).into(),
            ground_color: (s.ground_color * s.ambient_scale.max(0.0)).extend(1.0).into(),
            counts: [n_lights as u32, (s.shadows && s.shadow_mode != ShadowMode::Blob) as u32, s.debug_view, n_casc as u32],
            // near must match the projection (depth_jitter) or water depth would shift with it
            time: [shader_t, near * (1.0 + s.depth_jitter), far, s.view_distance.max(0.0)],
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            fog: [s.fog_density.max(0.0), s.fog_height_falloff.max(0.0), s.fog_start.max(0.0), s.fog_max.clamp(0.0, 1.0)],
            fog_color: s.fog_color.map(|c| c.extend(1.0)).unwrap_or(Vec4::ZERO).into(),
            sky_zenith: s.sky_zenith.extend(0.0).into(),
            sky_horizon: s.sky_horizon.extend(s.sun_size_deg.to_radians()).into(),
            cam_right: view.inverse().x_axis.truncate().normalize_or(Vec3::X).extend(0.0).into(),
            cam_up: view.inverse().y_axis.truncate().normalize_or(Vec3::Y).extend(0.0).into(),
            view: view.to_cols_array_2d(),
            cascade_splits: splits,
            cascade_texel: texels,
            cluster: [near, cluster_far, crate::lights::CLUSTER_Z as f32 / (cluster_far / near).ln(), s.view_distance.max(0.0) * (1.0 - s.view_fade.clamp(0.0, 1.0))],
            screen: [vw as f32, vh as f32, 1.0 / vw.max(1) as f32, 1.0 / vh.max(1) as f32],
            sky_sun: self.sky.sun.normalize_or(Vec3::Y).extend(1.0).into(),
            sky_sun_color: self.sky.sun_radiance.extend(self.sky.night).into(),
            sky_moon: self.sky.moon.normalize_or(Vec3::NEG_Y).extend(self.sky.moon_brightness).into(),
            sky_params: [s.sky_mode as f32, s.clouds.clamp(0.0, 1.0), shader_t * s.cloud_speed * 0.004, s.stars.max(0.0)],
            skybox: [
                if self.skybox.is_some() { s.skybox_blend + (s.skybox_night_blend - s.skybox_blend) * self.sky.night } else { 0.0 },
                s.skybox_rotation_deg.to_radians(),
                s.skybox_intensity,
                self.skybox.is_some() as u32 as f32,
            ],
            misc: [s.water_ssr as u32 as f32, s.water_refraction.max(0.0), s.water_caustics.max(0.0), s.atmosphere_intensity.max(0.0)],
            scene_min: [0.0; 4], // set after the instance pass
            scene_max: [0.0; 4],
            cascades_prev,
            shadow_sets: [(cur_set * MAX_CASCADES as u32) as f32, ((cur_set ^ 1) * MAX_CASCADES as u32) as f32, prev_weight, s.stud_relief.min(2) as f32],
            view_z: [-view.x_axis.z, -view.y_axis.z, -view.z_axis.z, -view.w_axis.z],
            shadow_band_a: [0.0; 4],
            shadow_band_b: [-1.0; 4],
            shadow_params: [0.0; 4],
            // y = baked single-tap lookup, z = blob count (decals in the blend pass), w = map shadow on
            shadow_opts: [
                s.shadow_dither as u32 as f32,
                // 1 = one filtered compare tap, 2 = one plain texel read (shadow_bake_taps 0)
                if s.shadow_mode == ShadowMode::Baked && s.shadow_bake_taps < 4 { if s.shadow_bake_taps == 0 { 2.0 } else { 1.0 } } else { 0.0 },
                blob_count as f32,
                (s.shadows && s.shadow_mode != ShadowMode::Blob) as u32 as f32,
            ],
            shadow_u: [[0.0; 4]; MAX_CASCADES * 2], // set once the cascade matrices are final
            shadow_v: [[0.0; 4]; MAX_CASCADES * 2],
            shadow_w: [[0.0; 4]; MAX_CASCADES * 2],
            shadow_k: [[0.0; 4]; MAX_CASCADES * 2],
            pushers: self.pushers,
            push: {
                // the GPU grass wind also sways Material::bend geometry (strength 0 = still)
                let w = self.grass.settings.wind;
                [self.push_count as f32, w[0] * w[2], w[1] * w[2], s.ambient_specular.max(0.0)]
            },
            // w = render.shade_skip (measuring bit mask, see RenderSettings)
            ldr: [s.exposure * self.sky.exposure_mul, s.saturation, s.vignette, s.shade_skip as f32],
            blobs,
        };

        // --- Instances -------------------------------------------------------------------------
        // Records live at stable slots (`InstancePool`); draws read them through id lists. GPU path:
        // `gpu_scene` keeps persistent objects and cull.wgsl fills the id lists (main view + shadow
        // cascades), only blended ids come from here. CPU path: every entity is gathered below, id
        // lists = [opaque by (sides, texture, mesh)] ++ [blended, back to front] ++ [casters per pass].
        // GPU-driven (main view, compute culling available): persistent scene + `cull.wgsl`;
        // otherwise every entity is gathered and frustum-culled here (render textures, flicker tool).
        let gpu = main && self.settings.gpu_culling && self.cull.is_some() && self.scene_gpu.is_some();
        let planes = frustum_planes(&view_proj);
        let cam_fwd_n = cam_fwd.normalize_or(Vec3::NEG_Z);
        // Per accepted instance (index `mi`): the slot of its GPU record and its bounding sphere. The
        // lists below only hold small sort keys + `mi`, so sorting never moves the 192-byte records.
        let mut slots: Vec<u32> = Vec::with_capacity(self.pool.recs.len());
        if main {
            self.pool.frame += 1;
            if self.pool.frame.is_multiple_of(30) {
                self.pool.sweep();
            }
        }
        self.pool.frame = self.pool.frame.max(1);
        let raws = &mut slots;
        let mut bounds: Vec<[f32; 4]> = Vec::with_capacity(raws.capacity());
        // (pipeline 0..3 << 56 | texture key << 28 | mesh, mi); opaque pipelines sort first
        let mut visible: Vec<(u64, u32)> = Vec::with_capacity(raws.capacity());
        // (view depth, double_sided, texture, mesh, mi)
        let mut blended: Vec<(f32, u8, u32, u32, u32, bool)> = vec![];
        let mut has_water = false;
        // (alpha-tested << 63 | texture key << 32 | mesh, mi)
        let mut casters: Vec<(u64, u32)> = Vec::with_capacity(raws.capacity());
        let fallback_mat = Material::default();
        // Material bind groups are keyed by (base, normal, height); `tex` below is an index into key_list.
        let mut key_ids: crate::scene::FxMap<(u32, u32, u32), u32> = Default::default();
        let mut key_list: Vec<(u32, u32, u32)> = vec![];
        let mut culled = 0u32;
        let mut lod_counts = [0u32; 4];
        // World bounds of everything that can be in the opaque depth buffer (water SSR skips rays
        // that never enter them).
        let (mut scene_min, mut scene_max) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let shadows_on = self.map_shadows();
        let lod_bias = self.settings.lod_distance_scale.max(0.01);
        let view_dist = if main { self.settings.view_distance.max(0.0) } else { 0.0 };
        if gpu {
            for id in std::mem::take(&mut self.material_touched) {
                let i = id as usize;
                if self.materials[i] != self.material_snap[i] {
                    self.material_snap[i] = self.materials[i].clone();
                    self.material_ver[i] = self.material_ver[i].wrapping_add(1);
                }
            }
            // baked mode: blob-shadowed entities (and their children) stay out of the baked map
            let pinned = if self.settings.shadow_mode == ShadowMode::Baked { crate::blob_shadow::blob_family(world) } else { Default::default() };
            self.scene.sync(world, &mut self.pool, &self.materials, &self.material_ver, &self.meshes, shadows_on, &pinned);
            let (mut b, w) = self.scene.blended(&planes, cam_pos, cam_fwd_n, lod_bias, layers, &self.meshes);
            b.sort_by_key(|e| e.4);
            for e in b {
                blended.push((e.0, e.1, e.2, e.3, raws.len() as u32, e.5));
                raws.push(e.4);
            }
            has_water = w;
            key_list = self.scene.key_list.clone();
            (scene_min, scene_max) = self.scene.scene_bounds();
        }
        for (ent, g, mr, lod) in world.query::<(hecs::Entity, &GlobalTransform, &MeshRenderer, Option<&Lod>)>().iter().filter(|_| !gpu) {
            if layers & (1u32 << (mr.layer & 31)) == 0 {
                continue;
            }
            let model = g.0;
            let scale = model.x_axis.truncate().length().max(model.y_axis.truncate().length()).max(model.z_axis.truncate().length());
            let mut mesh_id = mr.mesh;
            if let Some(lod) = lod {
                match lod.pick((model.w_axis.truncate() - cam_pos).length() / scale.max(1e-4) / lod_bias) {
                    Some((level, m)) => {
                        mesh_id = m;
                        lod_counts[level.min(3)] += 1;
                    }
                    None => {
                        culled += 1;
                        continue;
                    }
                }
            }
            let Some(mesh) = self.meshes.get(mesh_id.0 as usize).filter(|m| m.index_count > 0) else { continue };
            let mat = self.materials.get(mr.material.0 as usize).unwrap_or(&fallback_mat);
            let c = classify(&model, mr, mat, shadows_on);
            if c.skip {
                continue;
            }
            let (is_blend, is_mask, casts) = (c.blend, c.mask, c.casts);
            let center = model.transform_point3(mesh.bounds_center);
            let radius = mesh.bounds_radius * scale;
            let in_frustum = planes.iter().all(|p| p.truncate().dot(center) + p.w >= -radius)
                && (view_dist <= 0.0 || (center - cam_pos).length() - radius <= view_dist);
            // opacity 0: not drawn, still casts
            let drawn = in_frustum && !c.hidden;
            if !drawn {
                culled += 1;
                if !casts {
                    continue; // neither drawn nor a shadow caster: no GPU record needed
                }
            }
            let raw = c.raw;
            let key = c.tex_key;
            let tex = *key_ids.entry(key).or_insert_with(|| {
                key_list.push(key);
                key_list.len() as u32 - 1
            });
            let ekey = ent.to_bits().get();
            let mi = raws.len() as u32;
            raws.push(self.pool.put((ekey, false), &raw));
            bounds.push([center.x, center.y, center.z, radius]);
            if casts {
                // a faded entity casts with its unfaded record (full alpha, original alpha test)
                let ci = if let Some(r) = &c.shadow_raw {
                    raws.push(self.pool.put((ekey, true), r));
                    bounds.push([center.x, center.y, center.z, radius]);
                    raws.len() as u32 - 1
                } else {
                    mi
                };
                casters.push(((is_mask as u64) << 63 | (if is_mask { tex as u64 } else { 0 }) << 32 | mesh_id.0 as u64, ci));
            }
            if !drawn {
                continue;
            }
            if is_blend {
                has_water |= mat.water;
                blended.push(((center - cam_pos).dot(cam_fwd_n), mat.double_sided as u8 + 2 * c.surface, tex, mesh_id.0, mi, c.solid));
            } else {
                let pipe = (if is_mask || mat.ui { 2 } else { 0 }) + mat.double_sided as u64 + 4 * c.surface as u64;
                visible.push((pipe << 56 | (tex as u64) << 28 | mesh_id.0 as u64, mi));
                scene_min = scene_min.min(center - radius);
                scene_max = scene_max.max(center + radius);
            }
        }
        // (key, mi) order = (pipeline, texture, mesh), then spawn order within a batch
        visible.sort_unstable();
        if self.settings.reverse_draw_order {
            visible.reverse();
        }
        blended.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.4.cmp(&b.4))); // far -> near
        casters.sort_unstable();
        // per cascade: the casters whose bounding sphere touches the cascade's light-space box
        let cascade_casters: Vec<Vec<u32>> = cascade_boxes
            .iter()
            .map(|(lv, r, depth)| {
                (0..casters.len() as u32)
                    .filter(|&i| {
                        let b = bounds[casters[i as usize].1 as usize];
                        let rad = b[3];
                        let p = lv.transform_point3(Vec3::new(b[0], b[1], b[2]));
                        p.x.abs() <= r + rad && p.y.abs() <= r + rad && -p.z >= -rad && -p.z <= depth + rad
                    })
                    .collect()
            })
            .collect();

        // Shadow cache: which passes must be rendered; reused layers keep the matrix they were
        // rendered with (the shader samples them with that one).
        self.shadow_frame += 1;
        if !main {
            // render textures draw into the shared shadow layers
            self.invalidate_shadow_cache();
        }
        if gpu {
            // a layer is stale when a caster that changed (moved, spawned, despawned, deformed,
            // other material) touches the light box it was rendered with
            let reset = std::mem::take(&mut self.scene.shadow_reset);
            let touches = |c: &ShadowLayer, list: &[[f32; 4]]| {
                list.iter().any(|b| {
                    let p = c.lv.transform_point3(Vec3::new(b[0], b[1], b[2]));
                    let (r, rad) = (c.half, b[3]);
                    p.x.abs() <= r + rad && p.y.abs() <= r + rad && -p.z >= -rad && -p.z <= c.depth + rad
                })
            };
            for c in self.shadow_cache.iter_mut().filter(|c| c.valid) {
                if !c.dirty {
                    c.dirty = reset || touches(c, &self.scene.shadow_changes);
                }
                if c.static_ok && !c.static_dirty {
                    c.static_dirty = reset || touches(c, &self.scene.shadow_static_changes);
                }
            }
        }
        // A caster whose shadow lands inside cascade k's own depth slice (where the screen samples
        // cascade k) is urgent: that cascade re-renders the same frame. Only changes whose shadow
        // falls elsewhere wait for `shadow_refresh` (a moving hero must never cast a 20 Hz shadow).
        // Reach = how far the shadow extends from the caster: about its height / tan(sun elevation).
        let elev = (-shadow_dir.y).clamp(0.17, 1.0).asin();
        let reach_f = 1.0 + 2.0 / elev.tan();
        let in_slice = |k: usize, c: Vec3, r: f32| {
            let d = (c - cam_pos).dot(cam_fwd_n);
            let reach = r * reach_f + 0.5;
            let (z0, z1) = slices[k];
            let band = (z1 - z0) * 0.15; // cascade blend band
            d + reach >= z0 - band && d - reach <= z1 + band
        };
        let mut urgent_gpu = [false; MAX_CASCADES];
        if gpu {
            for (k, u) in urgent_gpu.iter_mut().enumerate().take(n_casc) {
                *u = self.scene.shadow_changes.iter().any(|b| in_slice(k, Vec3::new(b[0], b[1], b[2]), b[3]));
            }
        }
        let mut render_pass = vec![true; shadow_passes.len()];
        // static shadow cache: split passes draw the static copy + dynamic casters; need_static =
        // the static copy is re-rendered first (matrix changed or a static caster changed)
        let mut need_static = vec![true; shadow_passes.len()];
        // current-set cascades still holding the content (and matrix) of an older direction after a
        // sun step: the shader gets the previous set's lookup rows for them (`shadow_u/v/w/k`)
        let mut stale = [false; MAX_CASCADES];
        for (p, &(slot, layer)) in shadow_passes.iter().enumerate() {
            let k = slot % MAX_CASCADES;
            let mut content: u64 = 0xcbf2_9ce4_8422_2325;
            let mut near: u64 = 0xcbf2_9ce4_8422_2325;
            if gpu {
                content = 0;
            } else if shadows_on {
                for &i in &cascade_casters[p] {
                    let (key, ci) = casters[i as usize];
                    let b = bounds[ci as usize];
                    let r = &self.pool.recs[raws[ci as usize] as usize];
                    let m = &r.model;
                    // mesh + its vertex version, alpha test (cutoff, base alpha), transform
                    let ver = self.meshes.get(key as u32 as usize).map_or(0, |g| g.version) as u64;
                    let mut h = (key ^ ver << 40 ^ (r.params[3].to_bits() as u64) << 8 ^ r.base_color[3].to_bits() as u64) ^ content.rotate_left(5);
                    for col in m {
                        for v in col {
                            h = (h ^ v.to_bits() as u64).wrapping_mul(0x1000_0000_01b3);
                        }
                    }
                    content = h;
                    if in_slice(k, Vec3::new(b[0], b[1], b[2]), b[3]) {
                        near = h ^ near.rotate_left(7);
                    }
                }
            } else {
                content = 1;
            }
            let (dir, (center, radius, need)) = pass_fit[p];
            let mat = pass_mats[p];
            let c = &mut self.shadow_cache[layer as usize];
            // right after a sun step the new set has almost no weight in the cross-fade: its cascades
            // k > 0 keep their old content (and matrix) for k more frames, so the step re-renders one
            // cascade per frame instead of all of them in one frame
            let staggered = cache_on && fading.is_some() && p < n_casc && k > 0 && c.valid && self.shadow_frame < self.shadow_step_frame + k as u64;
            if staggered {
                stale[k] = true;
            }
            let reuse = staggered || cache_on && c.valid && c.dir == dir && {
                let same = c.mat == mat;
                let covers = (k > 0 || split_on) && (center - c.center).length() + need <= c.radius;
                let age = self.shadow_frame.saturating_sub(c.frame);
                let urgent = if gpu { urgent_gpu[k] } else { c.near != near };
                if if gpu { !c.dirty } else { c.content == content } {
                    same || covers
                } else {
                    k > 0 && !urgent && (same || covers) && age < self.settings.shadow_refresh[k - 1].max(1) as u64
                }
            };
            if reuse {
                render_pass[p] = false;
                pass_mats[p] = c.mat;
                let tx = c.texel;
                if p < n_casc { texels[k] = tx; } else { prev_texels[k] = tx; }
            } else if split_on && c.valid && c.static_ok && !c.static_dirty && c.dir == dir && (c.mat == mat || (center - c.center).length() + need <= c.radius) {
                // only dynamic casters changed and the old matrix still covers the slice: redraw
                // them over the static copy with that matrix (the static copy stays valid)
                need_static[p] = false;
                pass_mats[p] = c.mat;
                cascade_boxes[p] = (c.lv, c.half, c.depth);
                if p < n_casc { texels[k] = c.texel; } else { prev_texels[k] = c.texel; }
                c.dirty = false;
                c.frame = self.shadow_frame;
            } else {
                let tx = if p < n_casc { texels[k] } else { prev_texels[k] };
                let (lv, half, depth) = cascade_boxes[p];
                let keep_static = split_on && c.valid && c.static_ok && !c.static_dirty && c.mat == mat && c.dir == dir;
                need_static[p] = !keep_static;
                if split_on && render_pass[p] {
                    let why = if !c.valid || !c.static_ok { 0 } else if c.dir != dir { 1 } else if c.static_dirty { 2 } else if c.mat != mat { 3 } else { 4 };
                    self.static_why[why] += 1;
                }
                *c = ShadowLayer { valid: true, mat, texel: tx, dir, center, radius, content, frame: self.shadow_frame, lv, half, depth, dirty: false, near, static_ok: split_on, static_dirty: false, dyn_rect: None };
            }
        }
        if !self.map_shadows() {
            // shadows off / blob mode: the shader samples no map, so none is rendered
            render_pass.fill(false);
        }
        for (p, &(slot, _)) in shadow_passes.iter().enumerate() {
            let m = pass_mats[p];
            cascade_data[slot * CASCADE_SLOT as usize..slot * CASCADE_SLOT as usize + 64].copy_from_slice(bytemuck::bytes_of(&m.to_cols_array()));
            if p < n_casc {
                cascade_mats[slot] = m;
                cascades[slot] = m.to_cols_array_2d();
            } else {
                cascades_prev[slot - MAX_CASCADES] = m.to_cols_array_2d();
            }
        }
        globals.cascades = cascades;
        globals.cascades_prev = cascades_prev;
        // Shadow lookup of the PBR shader: per (set, cascade) three rows that take a world position
        // straight to the texel coordinate and the compare depth (uv flip, map size, half-texel shift
        // and depth bias folded in), the normal offset and the array layer. One dynamically indexed
        // uniform load instead of a matrix per pixel, the same code for both sets.
        {
            let size = shadow_size as f64;
            for set in 0..2usize {
                for k in 0..n_casc {
                    // a stale cascade of the current set (sun step, re-rendered a frame later) is
                    // replaced by the previous set's
                    let from_prev = set == 1 || (stale[k] && prev_weight > 0.0);
                    let (m, texel, base) = if from_prev {
                        (Mat4::from_cols_array_2d(&cascades_prev[k]), prev_texels[k], (cur_set ^ 1) * MAX_CASCADES as u32)
                    } else {
                        (cascade_mats[k], texels[k], cur_set * MAX_CASCADES as u32)
                    };
                    let row = |i: usize, mul: f64, add: f64| -> [f32; 4] {
                        let r = m.row(i);
                        [(r.x as f64 * mul) as f32, (r.y as f64 * mul) as f32, (r.z as f64 * mul) as f32, (r.w as f64 * mul + add) as f32]
                    };
                    let i = set * MAX_CASCADES + k;
                    globals.shadow_u[i] = row(0, 0.5 * size, 0.5 * size - 0.5);
                    globals.shadow_v[i] = row(1, -0.5 * size, 0.5 * size - 0.5);
                    globals.shadow_w[i] = row(2, 1.0, -0.0008);
                    // normal offset scaled by the cascade's texel size (no acne near, no peter-panning far)
                    globals.shadow_k[i] = [texel * 1.5, (base + k as u32) as f32, 0.0, 0.0];
                }
            }
            // transition band = the last 15% of a cascade's depth range
            let band = |k: usize| {
                let start = if k == 0 { 0.0 } else { splits[k - 1] };
                let end = splits[k];
                let b = start + (end - start) * 0.85;
                let d = (end - b).max(1e-3);
                (1.0 / d, -b / d)
            };
            for k in 0..n_casc - 1 {
                (globals.shadow_band_a[k], globals.shadow_band_b[k]) = band(k);
            }
            let (fa, fb) = band(n_casc - 1);
            globals.shadow_params = [1.0 / shadow_size, shadow_size - 0.5, fa, fb];
        }
        globals.cascade_texel = texels;
        self.queue.write_buffer_with_u32_and_u8_slice(&self.cascade_buf, 0, &cascade_data).map_err(js_err)?;

        // Opaque batches: runs of equal (pipeline, texture, mesh) -> one (indirect) draw each.
        let mut batches: Vec<(u8, u32, u32, u32, u32)> = vec![]; // (pipeline, texture, mesh, first, count)
        // nearest distance of a batch's instances to the camera (bounding sphere surface, then centre)
        let mut batch_near: Vec<(f32, f32)> = vec![];
        for (i, v) in visible.iter().enumerate() {
            let (pipe, tex, mesh_id) = ((v.0 >> 56) as u8, ((v.0 >> 28) & 0x0fff_ffff) as u32, (v.0 & 0x0fff_ffff) as u32);
            let b = bounds[v.1 as usize];
            let d = (Vec3::new(b[0], b[1], b[2]) - cam_pos).length();
            let near_d = ((d - b[3]).max(0.0), d);
            match batches.last_mut() {
                Some(b) if b.0 == pipe && b.1 == tex && b.2 == mesh_id => {
                    b.4 += 1;
                    let n = batch_near.last_mut().unwrap();
                    if near_d < *n {
                        *n = near_d;
                    }
                }
                _ => {
                    batches.push((pipe, tex, mesh_id, i as u32, 1));
                    batch_near.push(near_d);
                }
            }
        }
        // Draw order: per pipeline roughly front to back, so early-Z rejects hidden fragments before
        // they are shaded (the instance buffer keeps the batch layout; only the draw sequence changes).
        let mut draw_order: Vec<u32> = (0..batches.len() as u32).collect();
        draw_order.sort_by(|&a, &b| {
            let (na, nb) = (batch_near[a as usize], batch_near[b as usize]);
            batches[a as usize].0.cmp(&batches[b as usize].0).then(na.0.total_cmp(&nb.0)).then(na.1.total_cmp(&nb.1))
        });
        if self.settings.reverse_draw_order {
            draw_order.reverse();
        }
        // Hi-Z occlusion culling pays off only with enough geometry behind the occluders.
        let candidate_tris: u64 = if gpu { self.scene.main_tris_for(layers) } else { batches.iter().map(|b| (self.meshes[b.2 as usize].index_count / 3) as u64 * b.4 as u64).sum() };
        let mut use_hiz = gpu && self.settings.occlusion_culling && candidate_tris >= self.settings.occlusion_min_triangles as u64;
        if main {
            self.hiz_auto.0 += 1;
            if use_hiz && self.settings.occlusion_min_ratio > 0.0 && self.hiz_auto.0 < self.hiz_auto.4 {
                use_hiz = false;
            }
            if !use_hiz {
                self.hiz_auto.1 = 0;
            }
        }
        // Blended runs: only *adjacent* equal keys merge, so the back-to-front order is kept.
        // driven path: the blended ids follow the main + shadow slices the GPU fills
        let blend_base = if gpu { self.scene.id_layout().1 } else { visible.len() as u32 };
        let mut blend_runs: Vec<(u8, u32, u32, u32, u32)> = vec![];
        // solid fade (main view): faded entities drawn as their nearest surface, then blended
        // a surface set still compiling does not count: its draws are skipped until it is installed
        let solid_on = main && self.settings.solid_fade && self.fade_broken.iter().chain(self.surfaces.iter().filter(|s| s.drawable()).flat_map(|s| s.drawn_hdr().fade_broken.iter())).all(|b| !b.get());
        let mut solid_runs: Vec<(u8, u32, u32, u32, u32)> = vec![];
        for (i, b) in blended.iter().enumerate() {
            let runs = if solid_on && b.5 { &mut solid_runs } else { &mut blend_runs };
            let at = blend_base + i as u32;
            match runs.last_mut() {
                Some(r) if r.0 == b.1 && r.1 == b.2 && r.2 == b.3 && r.3 + r.4 == at => r.4 += 1,
                _ => runs.push((b.1, b.2, b.3, at, 1)),
            }
        }

        // Globals (written after the instance pass: they carry the scene bounds)
        if scene_min.x <= scene_max.x {
            // padded by the SSR hit tolerance
            globals.scene_min = (scene_min - 1.0).extend(0.0).into();
            globals.scene_max = (scene_max + 1.0).extend(0.0).into();
        } else {
            globals.scene_min = [1.0, 1.0, 1.0, 0.0];
            globals.scene_max = [-1.0, -1.0, -1.0, 0.0];
        }
        self.queue
            .write_buffer_with_u32_and_u8_slice(&self.globals_buf, 0, bytemuck::bytes_of(&globals))
            .map_err(js_err)?;

        let mut upload_bytes = 0u64;
        let shadow_instances: usize = cascade_casters.iter().enumerate().filter(|(p, _)| render_pass.get(*p).copied().unwrap_or(true)).map(|(_, c)| c.len()).sum();
        let total = if gpu { blend_base + blended.len() as u32 } else { (visible.len() + blended.len() + shadow_instances) as u32 };
        self.ensure_instance_capacity((self.pool.recs.len() as u32).max(1), total.max(1))?;
        // Instance records that changed (both paths share the slots)
        {
            let size = std::mem::size_of::<InstanceRaw>();
            for (a, b) in self.pool.take_ranges() {
                upload_bytes += ((b - a) * size) as u64;
                self.queue
                    .write_buffer_with_u32_and_u8_slice(&self.instance_buf, (a * size) as u32, bytemuck::cast_slice(&self.pool.recs[a..b]))
                    .map_err(js_err)?;
            }
        }
        let mut cascade_base = vec![];
        if gpu {
            // objects that changed, indirect args when group membership changed, blended ids
            let sg = self.scene_gpu.as_mut().unwrap();
            let (ng, nsg) = self.scene.group_count();
            let n_args = ng + gpu_scene::SHADOW_LISTS as u32 * nsg;
            if sg.ensure(&self.device, self.scene.slots().max(1), n_args.max(1), ng.max(1))? {
                self.scene.upload_all = true;
                self.scene.args_dirty = true;
            }
            for (a, b) in self.scene.take_dirty() {
                let objs = self.scene.objects(a, b);
                upload_bytes += (objs.len() * std::mem::size_of::<gpu_scene::GpuObject>()) as u64;
                sg.write_objects(&self.queue, a, &objs)?;
            }
            if std::mem::take(&mut self.scene.args_dirty) {
                upload_bytes += (self.scene.args.len() * 20) as u64;
                sg.write_args(&self.queue, &self.scene.args)?;
            }
            if !blended.is_empty() {
                let ids: Vec<u32> = blended.iter().map(|b| raws[b.4 as usize]).collect();
                upload_bytes += (ids.len() * 4) as u64;
                self.queue.write_buffer_with_u32_and_u8_slice(&self.visible_buf, blend_base * 4, bytemuck::cast_slice(&ids)).map_err(js_err)?;
            }
            // the GPU rewrote the id buffer: the CPU path's diff mirror is stale
            self.ids_uploaded.clear();
        } else {
            // Id lists: [opaque] ++ [blended] ++ [casters per rendered pass]
            let mut ids: Vec<u32> = std::mem::take(&mut self.scratch_ids);
            ids.clear();
            ids.reserve(total as usize);
            ids.extend(visible.iter().map(|v| raws[v.1 as usize]));
            ids.extend(blended.iter().map(|b| raws[b.4 as usize]));
            for (p, list) in cascade_casters.iter().enumerate() {
                cascade_base.push(ids.len() as u32);
                if render_pass.get(p).copied().unwrap_or(true) {
                    ids.extend(list.iter().map(|&i| raws[casters[i as usize].1 as usize]));
                }
            }
            // only the chunks that differ from what the id buffer holds
            const CH: usize = 256; // ids per chunk (1 KB)
            let prev = &self.ids_uploaded;
            let mut ranges: Vec<(usize, usize)> = vec![];
            let mut i = 0;
            while i < ids.len() {
                let e = (i + CH - i % CH).min(ids.len());
                if e > prev.len() || ids[i..e] != prev[i..e] {
                    match ranges.last_mut() {
                        Some(r) if r.1 == i => r.1 = e,
                        _ => ranges.push((i, e)),
                    }
                }
                i = e;
            }
            if ranges.len() > 16 {
                ranges = vec![(ranges[0].0, ranges[ranges.len() - 1].1)];
            }
            for (a, b) in ranges {
                upload_bytes += ((b - a) * 4) as u64;
                self.queue.write_buffer_with_u32_and_u8_slice(&self.visible_buf, (a * 4) as u32, bytemuck::cast_slice(&ids[a..b])).map_err(js_err)?;
            }
            // keep the allocations for the next frame: `ids` is now what the id buffer holds
            self.scratch_ids = std::mem::replace(&mut self.ids_uploaded, ids);
        }
        let n_records = self.pool.recs.len() as u32;
        // GPU counters of the driven path (1-3 frames old)
        let rb = if gpu { self.scene_gpu.as_ref().map(|s| { let l = s.last.borrow(); (l.counters, l.near.clone()) }) } else { None };
        if let Some((k, _)) = &rb {
            culled = k[0] + k[8];
            lod_counts = [k[4], k[5], k[6], k[7]];
        }

        let mut stats = FrameStats {
            width: self.size.0,
            height: self.size.1,
            canvas: [self.canvas_size.0, self.canvas_size.1],
            render_scale: self.settings.render_scale,
            culled,
            visible: if gpu { self.scene.main_count } else { visible.len() as u32 },
            transparent: blended.len() as u32,
            lod_levels: lod_counts,
            blob_shadows: blob_count as u32,
            shadow_mode: self.settings.shadow_mode,
            gpu_culling: gpu,
            lights: light_stats,
            cascades: splits[..n_casc].to_vec(),
            shadow_hash: cascade_mats[..n_casc].iter().flat_map(|m| m.to_cols_array()).enumerate().map(|(i, v)| v as f64 * (i as f64 * 0.618 + 1.0)).sum(),
            shadow_steps: self.shadow_step_count,
            instance_upload_bytes: upload_bytes,
            instance_slots: n_records,
            shadow_fade: prev_weight,
            shadow_stale: stale.iter().enumerate().map(|(k, &b)| (b as u32) << k).sum(),
            ..Default::default()
        };
        let groups: Vec<GpuBindGroup> = key_list.iter().map(|k| self.material_group(*k)).collect();
        let mut bind0_rt: Option<GpuBindGroup> = None;
        if self.bind0_t.is_none() || !main {
            let g = Some(self.device.create_bind_group(&GpuBindGroupDescriptor::new(
                &[
                    GpuBindGroupEntry::new_with_gpu_buffer(0, &self.globals_buf),
                    GpuBindGroupEntry::new_with_gpu_buffer(1, &self.instance_buf),
                    GpuBindGroupEntry::new_with_gpu_texture_view(2, &self.shadow_view),
                    GpuBindGroupEntry::new(3, &self.shadow_sampler),
                    GpuBindGroupEntry::new_with_gpu_buffer(4, &self.visible_buf),
                    GpuBindGroupEntry::new_with_gpu_texture_view(5, &depth),
                    GpuBindGroupEntry::new_with_gpu_buffer(6, &self.light_bufs.lights),
                    GpuBindGroupEntry::new_with_gpu_buffer(7, &self.light_bufs.grid),
                    GpuBindGroupEntry::new_with_gpu_buffer(8, &self.light_bufs.indices),
                    GpuBindGroupEntry::new_with_gpu_texture_view(9, &scene_color),
                    GpuBindGroupEntry::new_with_gpu_texture_view(10, &self.sky_gpu.lut_view),
                    GpuBindGroupEntry::new(11, &self.sky_gpu.sampler),
                    GpuBindGroupEntry::new_with_gpu_texture_view(12, &self.sky_gpu.skybox_view),
                ],
                &self.bgl0_t,
            )));
            if main {
                self.bind0_t = g;
            } else {
                bind0_rt = g;
            }
        }
        // adaptive quality: lower resolution also shortens the grass radius (vertex cost)
        let quality = ((self.settings.render_scale - self.settings.min_render_scale) / (1.0 - self.settings.min_render_scale).max(0.01)).clamp(0.0, 1.0);
        let grass_blades = if self.settings.grass && layers & 1 != 0 { self.grass.prepare(&self.device, &self.queue, cam_pos, shader_t, quality) } else { 0 };
        stats.grass_blades = grass_blades;
        // particles: upload [additive ++ alpha-blended]
        let (n_add, n_alpha) = if self.settings.particles {
            let (add, alpha) = crate::particles::collect(world, cam_pos, layers);
            let n = (add.len() + alpha.len()) as u32;
            if n > 0 {
                self.post.ensure_particles(&self.device, n)?;
                let mut all = add;
                let na = all.len() as u32;
                all.extend(alpha);
                self.queue.write_buffer_with_u32_and_u8_slice(&self.post.particle_buf, 0, bytemuck::cast_slice(&all)).map_err(js_err)?;
                (na, n - na)
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };
        stats.particles = n_add + n_alpha;
        if let Some(t) = self.timing.as_mut().filter(|_| main) {
            t.begin_frame();
        }
        let encoder = self.device.create_command_encoder();

        // --- Sky-view LUT (atmosphere), only when the atmosphere sky is on ---------------------
        // Its only inputs are the sun and moon directions and three intensities, so it is redrawn only
        // when one of them changed (a fixed time of day costs nothing).
        let lut_key = [
            globals.sky_sun[0], globals.sky_sun[1], globals.sky_sun[2],
            globals.sky_moon[0], globals.sky_moon[1], globals.sky_moon[2], globals.sky_moon[3],
            globals.misc[3], globals.sky_sun_color[3], 1.0,
        ];
        if self.settings.sky_mode == 1 && lut_key != self.sky_lut_key {
            self.sky_lut_key = lut_key;
            let att = GpuRenderPassColorAttachment::new_with_gpu_texture_view(GpuLoadOp::Clear, GpuStoreOp::Store, &self.sky_gpu.lut_view);
            let desc = GpuRenderPassDescriptor::new(&[JsNullable::wrap(att)]);
            desc.set_label("sky-lut");
            let pass = encoder.begin_render_pass(&desc).map_err(js_err)?;
            pass.set_pipeline(&self.sky_gpu.pipeline);
            pass.set_bind_group(0, Some(&self.sky_gpu.group));
            pass.draw(3);
            pass.end();
        }

        // --- GPU culling (compute): LOD, frustum, Hi-Z, shadow cascades -> id lists + indirect args
        if gpu {
            stats.hiz_active = use_hiz;
            let (ng, nsg) = self.scene.group_count();
            let mut pass_mask = 0u32;
            let (mut pass_split, mut static_mask) = (0u32, 0u32);
            let mut pass_lv = [[[0.0f32; 4]; 4]; gpu_scene::PASSES];
            let mut pass_box = [[0.0f32; 4]; gpu_scene::PASSES];
            if self.map_shadows() {
                for (p, &on) in render_pass.iter().enumerate().take(gpu_scene::PASSES) {
                    if on {
                        let (lv, r, depth) = cascade_boxes[p];
                        pass_mask |= 1 << p;
                        if split_on {
                            pass_split |= 1 << p;
                            if need_static[p] {
                                static_mask |= 1 << p;
                            }
                        }
                        pass_lv[p] = lv.to_cols_array_2d();
                        pass_box[p] = [r, depth, 0.0, 0.0];
                    }
                }
            }
            if let (Some(c), Some(sg)) = (self.cull.as_ref(), self.scene_gpu.as_mut()) {
                let params = gpu_scene::SceneParams {
                    planes: planes.map(|p| p.into()),
                    prev_view_proj: c.prev_view_proj.to_cols_array_2d(),
                    cam: [cam_pos.x, cam_pos.y, cam_pos.z, 1.0 / lod_bias],
                    hiz_size: [c.hiz_size.0 as f32, c.hiz_size.1 as f32],
                    count: self.scene.slots(),
                    flags: 1 | if use_hiz && c.hiz_valid { 2 } else { 0 },
                    hiz_mips: c.hiz_mips,
                    layers,
                    n_groups: ng,
                    n_sgroups: nsg,
                    pass_mask,
                    n_args: ng + gpu_scene::SHADOW_LISTS as u32 * nsg,
                    pass_split,
                    static_mask,
                    pass_lv,
                    pass_box,
                    view: [if main { self.settings.view_distance.max(0.0) } else { 0.0 }, 0.0, 0.0, 0.0],
                };
                let ts = self.timing.as_mut().filter(|_| main).and_then(|t| t.compute_writes(crate::gpu_timing::CULL));
                if let Some(hiz) = c.hiz_view() {
                    sg.encode(&self.device, &self.queue, &encoder, &self.visible_buf, self.ids_gen, hiz, c.generation, &params, ts)?;
                }
            }
            if let Some((k, _)) = &rb {
                stats.gpu_frustum_culled = k[0];
                stats.gpu_occluded = k[1];
                stats.gpu_visible = k[2];
                stats.gpu_triangles = k[9];
                stats.gpu_shadow_triangles = k[10];
                // Hi-Z auto off (the counters lag a few frames: skip the first 10 after enabling)
                let min_ratio = self.settings.occlusion_min_ratio;
                if use_hiz && min_ratio > 0.0 {
                    let a = &mut self.hiz_auto;
                    a.1 += 1;
                    if a.1 > 10 {
                        a.2 += k[1] as u64;
                        a.3 += (k[1] + k[2]) as u64;
                    }
                    if a.1 >= 70 {
                        let ratio = a.2 as f32 / a.3.max(1) as f32;
                        if ratio < min_ratio {
                            // each probe costs the pyramid for ~70 frames: back off while it keeps failing
                            a.4 = a.0 + a.5;
                            crate::log_info!("Hi-Z occlusion off for {} s: it culled {:.1}% of the opaque candidates (occlusion_min_ratio {:.0}%)", a.5 / 60, ratio * 100.0, min_ratio * 100.0);
                            a.5 = (a.5 * 2).min(3600);
                        } else {
                            a.5 = 300;
                        }
                        a.1 = 10;
                        a.2 = 0;
                        a.3 = 0;
                    }
                }
            }
        } else if main {
            if let Some(c) = self.cull.as_mut() {
                c.hiz_valid = false;
            }
        }

        // --- Shadow passes: one per cascade (opaque depth-only, alpha-tested casters sample their texture)
        {
            let todo: Vec<usize> = (0..shadow_passes.len()).filter(|&p| render_pass[p]).collect();
            let shadow_groups = if gpu && !todo.is_empty() { self.scene.shadow_groups(cam_pos, lod_bias) } else { vec![] };
            let dyn_groups = if split_on && !todo.is_empty() { self.scene.dynamic_shadow_groups() } else { vec![] };
            stats.shadow_passes_rendered = todo.len() as u32;
            stats.shadow_static_why = self.static_why;
            stats.shadow_passes_cached = (shadow_passes.len() - todo.len()) as u32;
            stats.shadow_cascades_rendered = render_pass.iter().take(n_casc).copied().collect();
            // render passes: (pass, target view, clear, id list) and a copy of the static layer
            // before each dynamic overlay (static shadow cache)
            // (pass, target view, clear, id list, restore: (static layer, texel rect)): split passes draw
            // the static copy (when stale) and then the dynamic casters over the restored layer
            let size = self.shadow_size;
            let dyn_spheres: Vec<[f32; 4]> = if split_on && !todo.is_empty() { self.scene.dynamic_spheres().collect() } else { vec![] };
            let mut jobs: Vec<(usize, GpuTextureView, bool, usize, Option<(usize, [u32; 4])>)> = vec![];
            for &p in &todo {
                let layer = shadow_passes[p].1 as usize;
                if split_on {
                    if need_static[p] {
                        jobs.push((p, self.static_shadow_view(layer)?, true, p, None));
                        stats.shadow_static_rendered += 1;
                    }
                    // texel rect of the dynamic casters now, united with last time's (old shadows)
                    let m = pass_mats[p];
                    let half = cascade_boxes[p].1.max(1e-4);
                    let mut rect: Option<[f32; 4]> = None;
                    for b in &dyn_spheres {
                        let c = m.project_point3(Vec3::new(b[0], b[1], b[2]));
                        let r = b[3] / half;
                        let (x0, x1) = ((c.x - r) * 0.5 + 0.5, (c.x + r) * 0.5 + 0.5);
                        let (y0, y1) = (0.5 - (c.y + r) * 0.5, 0.5 - (c.y - r) * 0.5);
                        if x1 < 0.0 || x0 > 1.0 || y1 < 0.0 || y0 > 1.0 {
                            continue;
                        }
                        rect = Some(match rect {
                            None => [x0, y0, x1, y1],
                            Some(q) => [q[0].min(x0), q[1].min(y0), q[2].max(x1), q[3].max(y1)],
                        });
                    }
                    let px = |q: [f32; 4]| -> [u32; 4] {
                        let f = |v: f32| (v.clamp(0.0, 1.0) * size as f32) as i64;
                        let (x0, y0) = ((f(q[0]) - 2).max(0) as u32, (f(q[1]) - 2).max(0) as u32);
                        let (x1, y1) = ((f(q[2]) + 3).min(size as i64) as u32, (f(q[3]) + 3).min(size as i64) as u32);
                        [x0, y0, x1.saturating_sub(x0).max(1), y1.saturating_sub(y0).max(1)]
                    };
                    let now = rect.map(px);
                    let c = &mut self.shadow_cache[layer];
                    let union = |a: Option<[u32; 4]>, b: Option<[u32; 4]>| match (a, b) {
                        (Some(a), Some(b)) => {
                            let (x0, y0) = (a[0].min(b[0]), a[1].min(b[1]));
                            let (x1, y1) = ((a[0] + a[2]).max(b[0] + b[2]), (a[1] + a[3]).max(b[1] + b[3]));
                            Some([x0, y0, x1 - x0, y1 - y0])
                        }
                        (a, None) => a,
                        (None, b) => b,
                    };
                    let restore = if need_static[p] { Some([0, 0, size, size]) } else { union(c.dyn_rect, now) };
                    c.dyn_rect = now;
                    jobs.push((p, self.shadow_layers[layer].clone(), false, p + gpu_scene::PASSES, restore.map(|r| (layer, r))));
                    stats.shadow_restored_texels += restore.map_or(0, |r| r[2] * r[3]);
                } else {
                    jobs.push((p, self.shadow_layers[layer].clone(), true, p, None));
                }
            }
            let n_pass = jobs.len();
            let ts = if n_pass > 0 { self.timing.as_mut().filter(|_| main).and_then(|t| t.split_writes(crate::gpu_timing::SHADOW)) } else { None };
            for (k, (p, view, clear, id_list, restore)) in jobs.iter().enumerate() {
                let (p, clear, id_list) = (*p, *clear, *id_list);
                let list = &cascade_casters[p];
                let (slot, _) = shadow_passes[p];
                let att = GpuRenderPassDepthStencilAttachment::new_with_gpu_texture_view(view);
                att.set_depth_clear_value(1.0);
                att.set_depth_load_op(if clear { GpuLoadOp::Clear } else { GpuLoadOp::Load });
                att.set_depth_store_op(GpuStoreOp::Store);
                let desc = GpuRenderPassDescriptor::new(&[]);
                desc.set_depth_stencil_attachment(&att);
                desc.set_label("shadow");
                if let Some((b, e)) = &ts {
                    if k == 0 && n_pass == 1 {
                        if let Some(i) = js_sys::Reflect::get(e, &"endOfPassWriteIndex".into()).ok().and_then(|v| v.as_f64()) {
                            b.set_end_of_pass_write_index(i as u32);
                        }
                        desc.set_timestamp_writes(b);
                    } else if k == 0 {
                        desc.set_timestamp_writes(b);
                    } else if k == n_pass - 1 {
                        desc.set_timestamp_writes(e);
                    }
                }
                let pass = encoder.begin_render_pass(&desc).map_err(js_err)?;
                if let Some((layer, r)) = restore {
                    if let Some((_, bg)) = self.static_shadow.get(*layer).and_then(|s| s.as_ref()) {
                        pass.set_pipeline(&self.shadow_restore.0);
                        pass.set_bind_group(0, Some(bg));
                        pass.set_scissor_rect(r[0], r[1], r[2], r[3]);
                        pass.draw(3);
                        pass.set_scissor_rect(0, 0, self.shadow_size, self.shadow_size);
                    }
                }
                if gpu && self.map_shadows() {
                    // one indirect draw per shadow group, filled by cull.wgsl for this pass
                    pass.set_bind_group(0, Some(&self.bind0_shadow[slot]));
                    let args = &self.scene_gpu.as_ref().unwrap().args_buf;
                    let (ng, nsg) = self.scene.group_count();
                    let mut bound: Option<(bool, u32)> = None;
                    let (lv, half, depth) = cascade_boxes[p];
                    let overlay = id_list >= gpu_scene::PASSES;
                    for &(mask, tex, mesh_id, g) in &shadow_groups {
                        // the dynamic overlay only needs groups that hold a dynamic caster
                        if overlay && !dyn_groups.get(g as usize).copied().unwrap_or(false) {
                            continue;
                        }
                        if !self.scene.shadow_group_in_box(g, &lv, half, depth) {
                            continue;
                        }
                        let mesh = &self.meshes[mesh_id as usize];
                        if mesh.index_count == 0 {
                            continue;
                        }
                        if bound.map(|b| b.0) != Some(mask) {
                            pass.set_pipeline(if mask { &self.shadow_mask_pipeline } else { &self.shadow_pipeline });
                        }
                        if mask && bound != Some((true, tex)) {
                            pass.set_bind_group(1, Some(&groups[tex as usize]));
                        }
                        bound = Some((mask, tex));
                        pass.set_vertex_buffer(0, Some(&mesh.vb));
                        pass.set_index_buffer(&mesh.ib, GpuIndexFormat::Uint32);
                        pass.draw_indexed_indirect_with_u32(args, (ng + id_list as u32 * nsg + g) * 20);
                        stats.shadow_draw_calls += 1;
                    }
                } else if self.map_shadows() && !list.is_empty() {
                    pass.set_bind_group(0, Some(&self.bind0_shadow[slot]));
                    let base = cascade_base[p];
                    let mut bound: Option<(bool, u32)> = None;
                    let mut i = 0usize;
                    while i < list.len() {
                        let key = casters[list[i] as usize].0;
                        let (mask, tex, mesh_id) = (key >> 63 == 1, ((key >> 32) & 0x7fff_ffff) as u32, key as u32);
                        let mut j = i;
                        while j < list.len() && casters[list[j] as usize].0 == key {
                            j += 1;
                        }
                        if bound.map(|b| b.0) != Some(mask) {
                            pass.set_pipeline(if mask { &self.shadow_mask_pipeline } else { &self.shadow_pipeline });
                        }
                        if mask && bound != Some((true, tex)) {
                            pass.set_bind_group(1, Some(&groups[tex as usize]));
                        }
                        bound = Some((mask, tex));
                        let mesh = &self.meshes[mesh_id as usize];
                        pass.set_vertex_buffer(0, Some(&mesh.vb));
                        pass.set_index_buffer(&mesh.ib, GpuIndexFormat::Uint32);
                        pass.draw_indexed_with_instance_count_and_first_index_and_base_vertex_and_first_instance(mesh.index_count, (j - i) as u32, 0, 0, base + i as u32);
                        stats.shadow_draw_calls += 1;
                        i = j;
                    }
                }
                pass.end();
            }
        }

        // Nothing blended (no transparent draws, particles or water): the opaque pass resolves
        // straight into the HDR target and the blend pass is skipped. Saves a full load + store of
        // the 4x MSAA HDR target, pure bandwidth (a few ms on integrated GPUs).
        // prewarm (main view, once a mesh exists): every lazily reached pipeline draws a 1x1 triangle
        let warm_mesh = if main && self.prewarm_pending { self.meshes.iter().position(|m| m.index_count >= 3) } else { None };
        let warm_mg = warm_mesh.map(|_| self.material_group((0, u32::MAX, u32::MAX)));
        if warm_mesh.is_some() {
            self.prewarm_pending = false;
            self.ldr_warm_pending = self.ldr.is_some();
            self.prewarmed = true;
            crate::log_info!(
                "prewarm: mask, blend{} and depth-equal pipelines drawn once (1x1){}",
                if self.settings.solid_fade { ", solid fade" } else { "" },
                if self.ldr.is_some() { ", the direct-output set follows once the driver built it" } else { "" }
            );
        } else if main {
            if !solid_runs.is_empty() {
                self.first_use(1, "solid fade (depth target + pipelines)");
            }
            if !blend_runs.is_empty() {
                self.first_use(2, "blend pipelines");
            }
        }
        let warm_solid = warm_mesh.is_some() && self.settings.solid_fade && self.fade_broken.iter().all(|b| !b.get());
        let blob_decals = if main { blob_count as u32 } else { 0 };
        let skip_blend = blob_decals == 0 && warm_mesh.is_none() && blend_runs.is_empty() && solid_runs.is_empty() && n_add + n_alpha == 0 && !has_water;
        // Direct output: the main view goes straight into an sRGB view of the canvas with the LDR
        // pipeline set (tonemap in the fragment shaders) when the composite would only tonemap.
        if !self.ldr_fail_stored && !self.ldr_check.failed.borrow().is_empty() {
            self.ldr_fail_stored = true;
            if !self.ldr_check.failed.borrow().iter().any(|f| f == "remembered") && !self.direct_fail_test {
                if let Some(st) = local_storage() {
                    let _ = st.set_item(DIRECT_FAIL_KEY, &self.gpu_key);
                }
            }
        }
        let mut direct_why = self.direct_blocked(main, has_water, grass_blades);
        let mut direct_view = None;
        if direct_why.is_empty() {
            if let Some((_, f)) = &self.ldr {
                let tex = self.context.get_current_texture().map_err(js_err)?;
                if (tex.width(), tex.height()) == self.size {
                    let d = GpuTextureViewDescriptor::new();
                    d.set_format(*f);
                    direct_view = Some(tex.create_view_with_descriptor(&d).map_err(js_err)?);
                } else {
                    direct_why = "size"; // canvas backing store differs from the scene size
                }
            }
        }
        if main {
            stats.direct_output = direct_view.is_some();
            stats.direct_blocked = direct_why;
            stats.lean = match &self.lean_set {
                None => String::new(),
                Some(_) if self.lean_pending > 0 => format!("compiling: {}", self.pbr_build.lean.describe()),
                Some(_) if self.lean_failed != 0 => format!("failed: {}", self.pbr_build.lean.describe()),
                Some(_) => format!("ready: {}", self.pbr_build.lean.describe()),
            };
        }
        if main && direct_view.is_some() {
            self.first_use(8, "direct output (LDR pipelines)");
        }
        let sp = match (&direct_view, &self.ldr) {
            (Some(_), Some((p, _))) => self.ldr_pipes(p),
            _ => self.hdr_pipes(),
        };
        // --- Opaque pass (indirect on the GPU path); keeps colour + depth for the blend pass ---
        {
            // without MSAA: the scene is drawn straight into the HDR target (into scene_color while
            // water samples it, copied into the HDR target before the blend pass)
            let single = self.samples == 1;
            let opaque_target = if let Some(v) = &direct_view { v } else if single && has_water { &scene_color } else { &msaa };
            let att = GpuRenderPassColorAttachment::new_with_gpu_texture_view(GpuLoadOp::Clear, GpuStoreOp::Store, opaque_target);
            if single {
            } else if skip_blend {
                att.set_resolve_target_gpu_texture_view(&hdr_view);
                if !self.immediate_gpu {
                    att.set_store_op(GpuStoreOp::Discard);
                }
            } else if has_water {
                // water refracts and reflects the opaque scene: resolved straight into the texture
                // the blend pass samples (no extra full-screen copy)
                att.set_resolve_target_gpu_texture_view(&scene_color);
            }
            let mut cc = self.settings.clear_color; // linear HDR target, alpha 1 = tonemapped
            if direct_view.is_some() {
                cc = self.ldr_clear(cc); // the composite's tonemap, on the CPU (no vignette)
            }
            let clear_a = if rtt.is_some_and(|i| self.rtts[i].opts.transparent) { 0.0 } else { 1.0 };
            att.set_clear_value_gpu_color_dict(&GpuColorDict::new(clear_a, cc.z as f64, cc.y as f64, cc.x as f64));
            // (not on the canvas texture of the direct output: it is fresh every frame, a load would make
            // the browser clear it first)
            if self.immediate_gpu && self.settings.sky && clear_a == 1.0 && direct_view.is_none() {
                // The sky pass at the end writes every sample no geometry covered, so nothing of
                // the old content survives and the clear of the 4x HDR target (about 1 ms at 1440p
                // on an integrated desktop GPU) is pure overhead. Tile-based GPUs keep the clear:
                // there a load is what costs.
                att.set_load_op(GpuLoadOp::Load);
            }
            let datt = GpuRenderPassDepthStencilAttachment::new_with_gpu_texture_view(&depth);
            datt.set_depth_clear_value(1.0);
            datt.set_depth_load_op(GpuLoadOp::Clear);
            datt.set_depth_store_op(GpuStoreOp::Store);
            let desc = GpuRenderPassDescriptor::new(&[JsNullable::wrap(att)]);
            desc.set_depth_stencil_attachment(&datt);
            desc.set_label("opaque");
            if let Some(w) = self.timing.as_mut().filter(|_| main).and_then(|t| t.render_writes(crate::gpu_timing::OPAQUE)) {
                desc.set_timestamp_writes(&w);
            }
            let pass = encoder.begin_render_pass(&desc).map_err(js_err)?;
            pass.set_bind_group(0, Some(&self.bind0));
            let mut bound_tex = u32::MAX;
            let mut bound_pipe = usize::MAX;
            if gpu {
                let args = self.scene_gpu.as_ref().unwrap().args_buf.clone();
                let near = rb.as_ref().map(|r| r.1.as_slice()).unwrap_or(&[]);
                let order = self.scene.draw_order(near, self.settings.reverse_draw_order, &planes, cam_pos, lod_bias);
                let prepass = self.settings.depth_prepass && sp.pbr.iter().all(|s| s.prepass_broken.iter().all(|b| !b.get()));
                if prepass {
                    // depth only for every opaque group (alpha-tested ones are shaded normally below)
                    let mut bound = usize::MAX;
                    for &(pipe, tex, mesh_id, g) in &order {
                        let mesh = &self.meshes[mesh_id as usize];
                        if pipe & 3 > 1 || mesh.index_count == 0 {
                            continue;
                        }
                        if pipe as usize != bound {
                            pass.set_pipeline(&sp.of((pipe >> 2) as usize).prepass[(pipe & 3) as usize]);
                            bound = pipe as usize;
                        }
                        if tex != bound_tex {
                            pass.set_bind_group(1, Some(&groups[tex as usize]));
                            bound_tex = tex;
                        }
                        pass.set_vertex_buffer(0, Some(&mesh.vb));
                        pass.set_index_buffer(&mesh.ib, GpuIndexFormat::Uint32);
                        pass.draw_indexed_indirect_with_u32(&args, g * 20);
                        stats.draw_calls += 1;
                    }
                }
                for (pipe, tex, mesh_id, g) in order {
                    let mesh = &self.meshes[mesh_id as usize];
                    if mesh.index_count == 0 {
                        continue;
                    }
                    let (set, pi) = (sp.of((pipe >> 2) as usize), (pipe & 3) as usize);
                    if set.pipeline_broken[pi].get() {
                        self.note_skipped_set(main, (pipe >> 2) as usize);
                        continue;
                    }
                    if pipe as usize != bound_pipe {
                        if prepass && pi <= 1 {
                            pass.set_pipeline(&set.prepass[2 + pi]);
                        } else {
                            pass.set_pipeline(&set.pipelines[pi]);
                        }
                        bound_pipe = pipe as usize;
                    }
                    if tex != bound_tex {
                        pass.set_bind_group(1, Some(&groups[tex as usize]));
                        bound_tex = tex;
                    }
                    pass.set_vertex_buffer(0, Some(&mesh.vb));
                    pass.set_index_buffer(&mesh.ib, GpuIndexFormat::Uint32);
                    pass.draw_indexed_indirect_with_u32(&args, g * 20);
                    stats.draw_calls += 1;
                }
                // drawn = the cull pass's count (readback); candidates = LOD-0 upper bound
                stats.candidate_triangles += self.scene.main_tris_for(layers);
                stats.triangles += stats.gpu_triangles as u64;
            }
            for &b in &draw_order {
                let (pipe, tex, mesh_id, first, count) = batches[b as usize];
                let (set, pi) = (sp.of((pipe >> 2) as usize), (pipe & 3) as usize); // pipeline index 0..3
                if set.pipeline_broken[pi].get() {
                    self.note_skipped_set(main, (pipe >> 2) as usize);
                    continue;
                }
                if pipe as usize != bound_pipe {
                    pass.set_pipeline(&set.pipelines[pi]);
                    bound_pipe = pipe as usize;
                }
                if tex != bound_tex {
                    pass.set_bind_group(1, Some(&groups[tex as usize]));
                    bound_tex = tex;
                }
                let mesh = &self.meshes[mesh_id as usize];
                pass.set_vertex_buffer(0, Some(&mesh.vb));
                pass.set_index_buffer(&mesh.ib, GpuIndexFormat::Uint32);
                pass.draw_indexed_with_instance_count_and_first_index_and_base_vertex_and_first_instance(mesh.index_count, count, 0, 0, first);
                stats.draw_calls += 1;
                // GPU path: upper bound (candidates); the exact count lives on the GPU.
                let tris = (mesh.index_count / 3) as u64 * count as u64;
                stats.triangles += tris;
                stats.candidate_triangles += tris;
            }
            if grass_blades > 0 {
                let mg = self.material_group((0, u32::MAX, u32::MAX));
                self.grass.draw(&pass, &self.bind0, &mg, grass_blades);
                stats.draw_calls += 1;
            }
            if let (Some(m), Some(mg)) = (warm_mesh, warm_mg.as_ref()) {
                pass.set_bind_group(0, Some(&self.bind0));
                for s in &sp.pbr {
                    for i in 0..4 {
                        if !s.pipeline_broken[i].get() {
                            self.warm_draw(&pass, &s.pipelines[i], mg, m);
                        }
                    }
                    if gpu && self.settings.depth_prepass {
                        for i in 2..4 {
                            if !s.prepass_broken[i].get() {
                                self.warm_draw(&pass, &s.prepass[i], mg, m);
                            }
                        }
                    }
                }
            }
            if self.settings.sky {
                // last: only pixels no geometry covered pass the depth test (less-equal at z = 1)
                pass.set_pipeline(&sp.sky);
                pass.set_bind_group(0, Some(&self.bind0));
                pass.draw(3);
            }
            pass.end();
        }

        // --- Hi-Z for the next frame: from the opaque depth, before solid fade adds the faded
        // entities to it (they must not occlude what is seen through them) ---------------------
        if gpu {
            if let Some(c) = self.cull.as_mut() {
                if use_hiz {
                    let ts = self.timing.as_mut().filter(|_| main).and_then(|t| t.compute_writes(crate::gpu_timing::HIZ));
                    c.encode_hiz(&encoder, view_proj, ts);
                } else {
                    c.hiz_valid = false;
                }
            }
        }

        // --- Solid fade: the faded entities' nearest surfaces into the scene depth (depth only,
        // no colour traffic, the depth buffer stays compressed); the blend pass tests against it
        // (equal = nearest). Until 2026-11-29 this was a per-sample frag_depth copy of the whole
        // scene depth into a second buffer: 1.3-3.4 ms at 7.3 Mpx with 4x MSAA on an RDNA3 iGPU.
        let mut fade_depth_pass = false;
        if !solid_runs.is_empty() || warm_solid {
            let datt = GpuRenderPassDepthStencilAttachment::new_with_gpu_texture_view(&depth);
            datt.set_depth_load_op(GpuLoadOp::Load);
            datt.set_depth_store_op(GpuStoreOp::Store);
            let desc = GpuRenderPassDescriptor::new(&[]);
            desc.set_depth_stencil_attachment(&datt);
            desc.set_label("fade-depth");
            if let Some(w) = self.timing.as_mut().filter(|_| main).and_then(|t| t.render_writes(crate::gpu_timing::FADE)) {
                desc.set_timestamp_writes(&w);
            }
            let pass = encoder.begin_render_pass(&desc).map_err(js_err)?;
            pass.set_bind_group(0, Some(&self.bind0));
            let mut bound = usize::MAX;
            for &(code, tex, mesh_id, first, count) in &solid_runs {
                if sp.of((code >> 1) as usize).fade_broken[(code & 1) as usize].get() {
                    self.note_skipped_set(main, (code >> 1) as usize);
                    continue;
                }
                if code as usize != bound {
                    pass.set_pipeline(&sp.of((code >> 1) as usize).fade[(code & 1) as usize]);
                    bound = code as usize;
                }
                pass.set_bind_group(1, Some(&groups[tex as usize]));
                let mesh = &self.meshes[mesh_id as usize];
                pass.set_vertex_buffer(0, Some(&mesh.vb));
                pass.set_index_buffer(&mesh.ib, GpuIndexFormat::Uint32);
                pass.draw_indexed_with_instance_count_and_first_index_and_base_vertex_and_first_instance(mesh.index_count, count, 0, 0, first);
                stats.draw_calls += 1;
            }
            if let (true, Some(m), Some(mg)) = (warm_solid, warm_mesh, warm_mg.as_ref()) {
                for s in &sp.pbr {
                    for i in 0..2 {
                        self.warm_draw(&pass, &s.fade[i], mg, m);
                    }
                }
            }
            pass.end();
            fade_depth_pass = true;
        }

        // --- Blend pass: back to front, depth read-only *and* bound as a texture (water) -----
        if !skip_blend {
            let single = self.samples == 1;
            if single && has_water {
                // the opaque scene went into scene_color (water reads it): continue in the HDR target
                let t = match rtt { None => self.targets.as_ref(), Some(i) => Some(&self.rtts[i].targets) };
                if let Some(t) = t {
                    let src = GpuTexelCopyTextureInfo::new(&t.scene_tex);
                    let dst = GpuTexelCopyTextureInfo::new(&t.hdr_tex);
                    encoder.copy_texture_to_texture_with_u32_sequence(&src, &dst, &nums(&[t.size.0.max(1), t.size.1.max(1)])).map_err(js_err)?;
                }
            }
            // immediate-mode GPUs keep the samples (free there) so the next opaque pass can skip its clear
            let store = if self.immediate_gpu || single { GpuStoreOp::Store } else { GpuStoreOp::Discard };
            let att = GpuRenderPassColorAttachment::new_with_gpu_texture_view(GpuLoadOp::Load, store, direct_view.as_ref().unwrap_or(&msaa));
            if !single {
                att.set_resolve_target_gpu_texture_view(&hdr_view);
            }
            // with solid fade the scene depth holds the nearest faded surfaces too
            let datt = GpuRenderPassDepthStencilAttachment::new_with_gpu_texture_view(&depth);
            datt.set_depth_read_only(true);
            let desc = GpuRenderPassDescriptor::new(&[JsNullable::wrap(att)]);
            desc.set_depth_stencil_attachment(&datt);
            desc.set_label("blend");
            if let Some(w) = self.timing.as_mut().filter(|_| main).and_then(|t| t.render_writes(crate::gpu_timing::BLEND)) {
                desc.set_timestamp_writes(&w);
            }
            let pass = encoder.begin_render_pass(&desc).map_err(js_err)?;
            if let Some(b0) = if main { &self.bind0_t } else { &bind0_rt } {
                pass.set_bind_group(0, Some(b0));
            }
            let mut bound_tex = u32::MAX;
            let mut bound_pipe = usize::MAX;
            // solid fade first: only the nearest faded surface passes (depth equal), blended once
            for &(code, tex, mesh_id, first, count) in &solid_runs {
                if sp.of((code >> 1) as usize).fade_broken[2 + (code & 1) as usize].get() {
                    continue;
                }
                pass.set_pipeline(&sp.of((code >> 1) as usize).fade[2 + (code & 1) as usize]);
                pass.set_bind_group(1, Some(&groups[tex as usize]));
                bound_tex = tex;
                let mesh = &self.meshes[mesh_id as usize];
                pass.set_vertex_buffer(0, Some(&mesh.vb));
                pass.set_index_buffer(&mesh.ib, GpuIndexFormat::Uint32);
                pass.draw_indexed_with_instance_count_and_first_index_and_base_vertex_and_first_instance(mesh.index_count, count, 0, 0, first);
                stats.draw_calls += 1;
                stats.transparent_draw_calls += 1;
                stats.solid_fade_draws += 1;
                let tris = (mesh.index_count / 3) as u64 * count as u64;
                stats.triangles += tris;
                stats.candidate_triangles += tris;
            }
            // blob shadow decals on the opaque (and solid-faded) scene, before anything transparent
            if blob_decals > 0 {
                pass.set_bind_group(1, Some(&self.post.particle_group)); // layout only: the blobs are in Globals
                pass.set_pipeline(&sp.blob);
                pass.draw_with_instance_count_and_first_vertex_and_first_instance(6, blob_decals, 0, 0);
                stats.draw_calls += 1;
                bound_tex = u32::MAX;
                bound_pipe = usize::MAX;
            }
            for &(code, tex, mesh_id, first, count) in &blend_runs {
                let (set, pi) = (sp.of((code >> 1) as usize), 4 + (code & 1) as usize);
                if set.pipeline_broken[pi].get() {
                    self.note_skipped_set(main, (code >> 1) as usize);
                    continue;
                }
                if code as usize != bound_pipe {
                    pass.set_pipeline(&set.pipelines[pi]);
                    bound_pipe = code as usize;
                }
                if tex != bound_tex {
                    pass.set_bind_group(1, Some(&groups[tex as usize]));
                    bound_tex = tex;
                }
                let mesh = &self.meshes[mesh_id as usize];
                pass.set_vertex_buffer(0, Some(&mesh.vb));
                pass.set_index_buffer(&mesh.ib, GpuIndexFormat::Uint32);
                pass.draw_indexed_with_instance_count_and_first_index_and_base_vertex_and_first_instance(mesh.index_count, count, 0, 0, first);
                stats.draw_calls += 1;
                stats.transparent_draw_calls += 1;
                let tris = (mesh.index_count / 3) as u64 * count as u64;
                stats.triangles += tris;
                stats.candidate_triangles += tris;
            }
            if let (Some(m), Some(mg)) = (warm_mesh, warm_mg.as_ref()) {
                for s in &sp.pbr {
                    if fade_depth_pass {
                        for i in 2..4 {
                            self.warm_draw(&pass, &s.fade[i], mg, m);
                        }
                    }
                    for i in 4..6 {
                        if !s.pipeline_broken[i].get() {
                            self.warm_draw(&pass, &s.pipelines[i], mg, m);
                        }
                    }
                }
            }
            // particles: additive first (order-independent), then alpha-blended far -> near
            if n_add + n_alpha > 0 {
                pass.set_bind_group(1, Some(&self.post.particle_group));
                if n_add > 0 {
                    pass.set_pipeline(&sp.particle_additive);
                    pass.draw_with_instance_count_and_first_vertex_and_first_instance(6, n_add, 0, 0);
                    stats.draw_calls += 1;
                }
                if n_alpha > 0 {
                    pass.set_pipeline(&sp.particle_alpha);
                    pass.draw_with_instance_count_and_first_vertex_and_first_instance(6, n_alpha, 0, n_add);
                    stats.draw_calls += 1;
                }
            }
            pass.end();
        }

        // Prewarm of the direct-output set while the HDR path draws: one triangle per LDR pipeline
        // into a 1x1 target of the canvas view format (mobile drivers compile on first draw).
        // Only once the driver built all of them: a failed pipeline would invalidate the frame.
        if main && self.ldr_warm_pending && self.ldr_check.pending.get() == 0 {
            self.ldr_warm_pending = false;
            let mesh = self.meshes.iter().position(|m| m.index_count >= 3);
            if let (true, Some(m)) = (self.ldr_check.healthy(), mesh) {
                let mg = self.material_group((0, u32::MAX, u32::MAX));
                if let Some((lp, f)) = &self.ldr {
                    self.prewarm_ldr(&encoder, lp, *f, &mg, m)?;
                }
            }
        }

        // --- Post: bloom + depth darkening + tonemap -> canvas ------------------------------
        self.post.exposure_mul = self.sky.exposure_mul;
        if main && !self.settings.freeze_time {
            self.post.grain_frame = self.post.grain_frame.wrapping_add(1);
        }
        self.post.grain_px = if main { self.settings.render_scale.clamp(0.25, 1.0) } else { 1.0 };
        self.post.flare = if main { self.lens_flare(view_proj, cam_pos) } else { ([0.0; 4], [0.0; 4]) };
        if direct_view.is_none() {
            let bloom_on = self.settings.bloom && self.settings.debug_view == 0;
            let ts = self.timing.as_mut().filter(|_| main && bloom_on).and_then(|t| t.split_writes(crate::gpu_timing::BLOOM));
            let ts_comp = self.timing.as_mut().filter(|_| main).and_then(|t| t.split_writes(crate::gpu_timing::POST));
            let nf = (near * (1.0 + self.settings.depth_jitter), far);
            match rtt {
                None => {
                    let surface = self.context.get_current_texture().map_err(js_err)?;
                    let surface_view = surface.create_view().map_err(js_err)?;
                    if let Some(t) = self.targets.as_mut() {
                        self.post.ensure_bloom(&self.device, t, self.settings.bloom)?;
                    }
                    if let Some(t) = &self.targets {
                        self.post.encode(&self.queue, &encoder, t, &self.settings, nf, &surface_view, false, false, ts, ts_comp)?;
                    }
                }
                Some(i) => {
                    self.post.ensure_bloom(&self.device, &mut self.rtts[i].targets, self.settings.bloom)?;
                    let rt = &self.rtts[i];
                    self.post.encode(&self.queue, &encoder, &rt.targets, &self.settings, nf, &rt.view0, true, rt.opts.transparent, ts, ts_comp)?;
                }
            }
        }

        // --- Counter readback ---------------------------------------------------------------
        let mut readback = false;
        if gpu {
            if let Some(sg) = self.scene_gpu.as_mut() {
                readback = sg.encode_readback(&self.device, &encoder, self.scene.group_count().0);
            }
        }
        let slow = self.settings.gpu_slow_ms;
        if main && slow > 0.0 {
            self.encode_slow(&encoder, slow)?;
        }
        if let Some(t) = self.timing.as_ref().filter(|_| main) {
            t.encode_resolve(&encoder);
        }
        if main && rtt.is_none() && self.frame_probe_auto > 0 {
            self.frame_probe_auto -= 1;
            self.frame_probe_armed |= self.frame_probe_auto == 0;
        }
        let frame_probe = if main && rtt.is_none() && self.frame_probe_armed {
            self.frame_probe_armed = false;
            Some(self.encode_frame_probe(&encoder, &stats, gpu, direct_view.is_some()))
        } else {
            None
        };
        self.queue.submit(&[encoder.finish()]);
        if let Some(p) = frame_probe {
            crate::frame_probe::finish(p, self.frame_probe_result.clone());
        }
        if main {
            let t0 = crate::log::now_ms();
            self.pacing.submitted(t0);
            self.last_drew = true;
            stats.pacing = self.pacing.stats.clone();
            let shared = self.pacing.shared.clone();
            let done = self.queue.on_submitted_work_done();
            wasm_bindgen_futures::spawn_local(async move {
                let _ = wasm_bindgen_futures::JsFuture::from(done).await;
                shared.borrow_mut().resolve(t0, crate::log::now_ms());
            });
        }
        if let Some(t) = self.timing.as_ref().filter(|_| main) {
            t.start_readback();
            if !self.timing_hidden {
                stats.gpu_ms = Some(*t.last.borrow());
            }
        }
        if readback {
            if let Some(sg) = &self.scene_gpu {
                sg.start_readback();
            }
        }
        if main {
            self.stats = stats;
        }
        Ok(())
    }
}

/// Frustum planes (xyz = normal, w = d), for WebGPU clip space (z in 0..1).
fn frustum_planes(m: &Mat4) -> [Vec4; 6] {
    let r0 = m.row(0);
    let r1 = m.row(1);
    let r2 = m.row(2);
    let r3 = m.row(3);
    let n = |p: Vec4| p / p.truncate().length();
    [
        n(r3 + r0),
        n(r3 - r0),
        n(r3 + r1),
        n(r3 - r1),
        n(r2),
        n(r3 - r2),
    ]
}

/// Storage buffers of the clustered lighting (grown on demand; growth rebuilds bind group 0).
pub(crate) struct LightBufs {
    pub lights: GpuBuffer,
    pub grid: GpuBuffer,
    pub indices: GpuBuffer,
    light_cap: u32,
    index_cap: u32,
}

impl LightBufs {
    fn buf(device: &GpuDevice, bytes: u32) -> Result<GpuBuffer, String> {
        device.create_buffer(&GpuBufferDescriptor::new(bytes.max(16), gpu_buffer_usage::STORAGE | gpu_buffer_usage::COPY_DST)).map_err(js_err)
    }
    fn new(device: &GpuDevice, light_cap: u32, index_cap: u32) -> Result<Self, String> {
        Ok(Self {
            lights: Self::buf(device, light_cap * std::mem::size_of::<crate::lights::GpuLight>() as u32)?,
            grid: Self::buf(device, crate::lights::CLUSTERS * 8)?,
            indices: Self::buf(device, index_cap * 4)?,
            light_cap,
            index_cap,
        })
    }
    /// Grows the buffers; true if they were replaced (bind groups must be rebuilt).
    fn ensure(&mut self, device: &GpuDevice, lights: u32, indices: u32) -> Result<bool, String> {
        let mut changed = false;
        if lights > self.light_cap {
            self.light_cap = lights.next_power_of_two();
            self.lights = Self::buf(device, self.light_cap * std::mem::size_of::<crate::lights::GpuLight>() as u32)?;
            changed = true;
        }
        if indices > self.index_cap {
            self.index_cap = indices.next_power_of_two();
            self.indices = Self::buf(device, self.index_cap * 4)?;
            changed = true;
        }
        Ok(changed)
    }
}

/// RGBA bytes of an ImageBitmap (2D canvas, not premultiplied; fallback upload path).
fn bitmap_pixels(bmp: &ImageBitmap, w: u32, h: u32) -> Result<Vec<u8>, String> {
    let canvas = OffscreenCanvas::new(w, h).map_err(js_err)?;
    let ctx: OffscreenCanvasRenderingContext2d =
        canvas.get_context("2d").map_err(js_err)?.ok_or("no 2d context")?.unchecked_into();
    ctx.draw_image_with_image_bitmap(bmp, 0.0, 0.0).map_err(js_err)?;
    Ok(ctx.get_image_data(0, 0, w as i32, h as i32).map_err(js_err)?.data().0)
}

/// Uploads a known colour with `copyExternalImageToTexture` and reads it back: false when the
/// driver silently writes zeros (PowerVR B-Series, Android Chrome).
async fn probe_external_copy(device: &GpuDevice, queue: &GpuQueue) -> Result<bool, String> {
    const S: u32 = 4;
    let canvas = OffscreenCanvas::new(S, S).map_err(js_err)?;
    let ctx: OffscreenCanvasRenderingContext2d =
        canvas.get_context("2d").map_err(js_err)?.ok_or("no 2d context")?.unchecked_into();
    ctx.set_fill_style_str("rgb(200,150,50)");
    ctx.fill_rect(0.0, 0.0, S as f64, S as f64);
    let bmp = canvas.transfer_to_image_bitmap().map_err(js_err)?;
    let desc = GpuTextureDescriptor::new(
        GpuTextureFormat::Rgba8unorm,
        &nums(&[S, S]),
        gpu_texture_usage::COPY_DST | gpu_texture_usage::COPY_SRC | gpu_texture_usage::RENDER_ATTACHMENT,
    );
    desc.set_label("external-copy probe");
    let tex = device.create_texture(&desc).map_err(js_err)?;
    queue
        .copy_external_image_to_texture_with_u32_sequence(
            &GpuCopyExternalImageSourceInfo::new(&bmp),
            &GpuCopyExternalImageDestInfo::new(&tex),
            &nums(&[S, S]),
        )
        .map_err(js_err)?;
    let buf = device
        .create_buffer(&GpuBufferDescriptor::new(256 * S, gpu_buffer_usage::MAP_READ | gpu_buffer_usage::COPY_DST))
        .map_err(js_err)?;
    let enc = device.create_command_encoder();
    let dst = GpuTexelCopyBufferInfo::new(&buf);
    dst.set_bytes_per_row(256);
    dst.set_rows_per_image(S);
    enc.copy_texture_to_buffer_with_u32_sequence(&GpuTexelCopyTextureInfo::new(&tex), &dst, &nums(&[S, S]))
        .map_err(js_err)?;
    queue.submit(&[enc.finish()]);
    wasm_bindgen_futures::JsFuture::from(js_sys::Promise::from(JsValue::from(buf.map_async(gpu_map_mode::READ))))
        .await
        .map_err(js_err)?;
    let range = buf.get_mapped_range().map_err(|e| format!("{e:?}"))?;
    let px = js_sys::Uint8Array::new(&range).to_vec();
    buf.unmap();
    buf.destroy();
    tex.destroy();
    bmp.close();
    let p = &px[256 + 4..256 + 8];
    Ok(p[0].abs_diff(200) < 8 && p[1].abs_diff(150) < 8 && p[2].abs_diff(50) < 8 && p[3] > 200)
}
