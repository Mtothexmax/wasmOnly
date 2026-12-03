//! HDR scene targets and post-processing: bloom (dual-filter mip chain), depth darkening,
//! exposure + ACES tonemapping. Also the sky pipeline (drawn in the opaque pass) and the particle
//! pipelines (drawn in the blend pass).
//!
//! Frame: opaque pass (+ sky) and blend pass (+ particles) render into a 4x MSAA `rgba16float`
//! target, which resolves into `hdr`. Then: prefilter -> bloom mip 0, down to mip n-1, up again
//! (additive), composite (HDR + bloom, darkening, tonemap) -> output (canvas or a render texture).

use bytemuck::{Pod, Zeroable};
use js_sys::JsNullable;
use wasm_bindgen::JsCast;
use web_sys::*;

pub(crate) const HDR_FORMAT: GpuTextureFormat = GpuTextureFormat::Rgba16float;
/// Half-resolution linear view depth (depth darkening taps).
const LIN_FORMAT: GpuTextureFormat = GpuTextureFormat::R32float;
/// Half-resolution (linear depth, darkening) written by `fs_depthdark`, upsampled by the composite.
const DARK_FORMAT: GpuTextureFormat = GpuTextureFormat::Rg16float;
/// 5 mips from quarter resolution: the glow reaches far enough; every mip is two render passes.
const MAX_BLOOM_MIPS: u32 = 5;
/// Uniform slot stride (minUniformBufferOffsetAlignment).
const SLOT: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub(crate) struct PostParams {
    pub a: [f32; 4],
    pub b: [f32; 4],
    pub c: [f32; 4],
    pub d: [f32; 4],
    pub e: [f32; 4],
    /// Colour grading, vignette shape, grain (composite only; see `fs_composite`).
    pub g: [[f32; 4]; 8],
}

/// Colour grading in display space, after tonemapping (`RenderSettings::grade`). Default = neutral
/// (costs nothing). Order: white balance -> lift/gamma/gain -> contrast -> split toning ->
/// saturation. [`Grade::preset`] gives looks ("warm", "cool", "fade", "vivid", "noir", "night",
/// "golden"); API `render {grade: {preset: "warm", temperature: 0.2, ..}}`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Grade {
    /// White balance: -1 blue .. 1 yellow.
    pub temperature: f32,
    /// -1 green .. 1 magenta.
    pub tint: f32,
    /// Added to the shadows (0 = neutral): `c = gain * (c + lift * (1 - c))`.
    pub lift: [f32; 3],
    /// Midtone power (1 = neutral; > 1 brightens).
    pub gamma: [f32; 3],
    /// Highlights multiplier (1 = neutral).
    pub gain: [f32; 3],
    /// Contrast around `pivot` (1 = neutral).
    pub contrast: f32,
    pub pivot: f32,
    /// Split toning: colours soft-light blended into the shadows / highlights (display-space
    /// RGB 0..1; 0.5 grey = neutral; the API also takes "#rrggbb").
    pub split_shadows: [f32; 3],
    pub split_highlights: [f32; 3],
    /// -1 (more shadows) .. 1 (more highlights).
    pub split_balance: f32,
    /// Multiplies `RenderSettings::saturation`.
    pub saturation: f32,
}

impl Default for Grade {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            tint: 0.0,
            lift: [0.0; 3],
            gamma: [1.0; 3],
            gain: [1.0; 3],
            contrast: 1.0,
            pivot: 0.5,
            split_shadows: [0.5; 3],
            split_highlights: [0.5; 3],
            split_balance: 0.0,
            saturation: 1.0,
        }
    }
}

impl Grade {
    pub const PRESETS: [&'static str; 8] = ["neutral", "warm", "cool", "fade", "vivid", "noir", "night", "golden"];

    /// Blend of two grades (`k` 0 = `a`, 1 = `b`), e.g. day -> night per frame by `sky.night`.
    pub fn lerp(a: &Grade, b: &Grade, k: f32) -> Grade {
        let k = k.clamp(0.0, 1.0);
        let f = |x: f32, y: f32| x + (y - x) * k;
        let v = |x: [f32; 3], y: [f32; 3]| [f(x[0], y[0]), f(x[1], y[1]), f(x[2], y[2])];
        Grade {
            temperature: f(a.temperature, b.temperature),
            tint: f(a.tint, b.tint),
            lift: v(a.lift, b.lift),
            gamma: v(a.gamma, b.gamma),
            gain: v(a.gain, b.gain),
            contrast: f(a.contrast, b.contrast),
            pivot: f(a.pivot, b.pivot),
            split_shadows: v(a.split_shadows, b.split_shadows),
            split_highlights: v(a.split_highlights, b.split_highlights),
            split_balance: f(a.split_balance, b.split_balance),
            saturation: f(a.saturation, b.saturation),
        }
    }

    /// A named look (see [`Grade::PRESETS`]).
    pub fn preset(name: &str) -> Option<Self> {
        let n = Self::default();
        Some(match name {
            "neutral" => n,
            "warm" => Self { temperature: 0.35, tint: 0.05, gain: [1.03, 1.0, 0.96], contrast: 1.05, ..n },
            "cool" => Self { temperature: -0.35, lift: [0.0, 0.01, 0.03], contrast: 1.03, ..n },
            "fade" => Self { lift: [0.08, 0.08, 0.09], gain: [0.96, 0.96, 0.95], contrast: 0.85, saturation: 0.8, ..n },
            "vivid" => Self { contrast: 1.15, saturation: 1.3, split_shadows: [0.45, 0.5, 0.58], split_highlights: [0.58, 0.54, 0.46], ..n },
            "noir" => Self { contrast: 1.3, lift: [0.02; 3], saturation: 0.0, ..n },
            "night" => Self { temperature: -0.5, lift: [0.0, 0.01, 0.04], gain: [0.92, 0.95, 1.05], saturation: 0.85, ..n },
            "golden" => Self { temperature: 0.5, split_highlights: [0.65, 0.55, 0.4], split_shadows: [0.48, 0.47, 0.52], contrast: 1.05, ..n },
            _ => return None,
        })
    }
}

/// Size-dependent resources of one render target (the canvas, or one render texture).
pub(crate) struct PostTargets {
    pub size: (u32, u32),
    pub msaa: GpuTextureView,
    pub depth: GpuTextureView,
    pub hdr_view: GpuTextureView,
    /// Textures behind `hdr_view` / `scene_color` (copies without MSAA).
    pub hdr_tex: GpuTexture,
    pub scene_tex: GpuTexture,
    /// The resolved opaque scene for water refraction/reflection (resolve target of the opaque pass
    /// while water is visible; the blend pass samples it and resolves the final image into `hdr_view`).
    pub scene_color: GpuTextureView,
    bloom: BloomChain,
}

/// Bloom mips + the post params/bind groups that depend on them (rebuilt by `Post::ensure_bloom`).
struct BloomChain {
    /// false: 1x1 placeholder, no bloom pass runs
    on: bool,
    views: Vec<GpuTextureView>,
    sizes: Vec<(u32, u32)>,
    params: GpuBuffer,
    pre_group: GpuBindGroup,
    /// down_groups[i] samples mip i (writes mip i+1); up_groups[i] samples mip i (adds onto mip i-1).
    down_groups: Vec<GpuBindGroup>,
    up_groups: Vec<GpuBindGroup>,
    comp_group: GpuBindGroup,
    /// Half-resolution linear depth (written by `fs_lindepth`, read by the composite).
    lin_view: GpuTextureView,
    lin_group: GpuBindGroup,
    /// Half-resolution (depth, darkening) (written by `fs_depthdark` from `lin_view`).
    dark_view: GpuTextureView,
    dark_group: GpuBindGroup,
}

pub(crate) struct Post {
    pub sky_pipeline: GpuRenderPipeline,
    /// Direct-output variants (LDR canvas view, tonemap in the shader): sky, (additive, alpha) particles.
    pub sky_ldr: Option<GpuRenderPipeline>,
    pub particle_ldr: Option<(GpuRenderPipeline, GpuRenderPipeline)>,
    /// Exposure multiplier from the day/night cycle (set by the renderer each frame).
    pub exposure_mul: f32,
    /// Frame counter for the animated film grain.
    pub grain_frame: u32,
    /// Lens flare for the next composite: (sun uv x, y, strength, disk radius in uv height) and
    /// (sun colour rgb, expected disk luminance). Set by the renderer per view; strength 0 = off.
    pub flare: ([f32; 4], [f32; 4]),
    /// Target pixels per device pixel for the grain cell size (`render_scale` on the canvas, 1 for render textures).
    pub grain_px: f32,
    pub particle_additive: GpuRenderPipeline,
    pub particle_alpha: GpuRenderPipeline,
    /// Blob shadow decals (multiply), HDR and direct-output variant.
    pub blob: GpuRenderPipeline,
    pub blob_ldr: Option<GpuRenderPipeline>,
    pub bgl_particles: GpuBindGroupLayout,
    pub particle_buf: GpuBuffer,
    pub particle_cap: u32,
    pub particle_group: GpuBindGroup,
    prefilter: GpuRenderPipeline,
    down: GpuRenderPipeline,
    up: GpuRenderPipeline,
    /// [gamma-encoded output (canvas), linear output into an sRGB texture (render-to-texture)];
    /// index 1 = with FXAA (built only without MSAA, used while `RenderSettings::fxaa`)
    composite_canvas: [Option<GpuRenderPipeline>; 2],
    composite_srgb: [Option<GpuRenderPipeline>; 2],
    bgl_post: GpuBindGroupLayout,
    bgl_comp: GpuBindGroupLayout,
    /// Half-resolution linear depth for depth darkening (`fs_lindepth`).
    bgl_lin: GpuBindGroupLayout,
    lin_pipeline: GpuRenderPipeline,
    /// Half-resolution depth darkening (`fs_depthdark`).
    bgl_dark: GpuBindGroupLayout,
    dark_pipeline: GpuRenderPipeline,
    sampler: GpuSampler,
}

/// Pipeline constants of the direct-output (LDR) variants.
pub(crate) fn ldr_consts() -> js_sys::Object {
    let o = js_sys::Object::new();
    let _ = js_sys::Reflect::set(&o, &"LDR_OUT".into(), &1.0.into());
    o
}

fn js_err(e: wasm_bindgen::JsValue) -> String {
    e.dyn_ref::<js_sys::Error>().map(|e| String::from(e.message())).unwrap_or_else(|| format!("{e:?}"))
}

fn nums(v: &[u32]) -> Vec<js_sys::Number> {
    v.iter().map(|x| js_sys::Number::from(*x)).collect()
}

fn fullscreen(device: &GpuDevice, module: &GpuShaderModule, layout: &GpuPipelineLayout, vs_entry: &str, fs_entry: &str, target: GpuColorTargetState, constants: Option<&js_sys::Object>, label: &str) -> Result<GpuRenderPipeline, String> {
    let vs = GpuVertexState::new(module);
    vs.set_entry_point(vs_entry);
    let fs = GpuFragmentState::new(module, &[JsNullable::wrap(target)]);
    fs.set_entry_point(fs_entry);
    if let Some(c) = constants {
        fs.set_constants(c.unchecked_ref());
    }
    let d = GpuRenderPipelineDescriptor::new(layout, &vs);
    d.set_label(label);
    d.set_fragment(&fs);
    device.create_render_pipeline(&d).map_err(js_err)
}

fn additive_blend() -> GpuBlendState {
    let c = GpuBlendComponent::new();
    c.set_src_factor(GpuBlendFactor::One);
    c.set_dst_factor(GpuBlendFactor::One);
    c.set_operation(GpuBlendOperation::Add);
    let a = GpuBlendComponent::new();
    a.set_src_factor(GpuBlendFactor::Zero);
    a.set_dst_factor(GpuBlendFactor::One);
    a.set_operation(GpuBlendOperation::Add);
    GpuBlendState::new(&a, &c)
}

/// dst * src (blob shadow decals darken what is there; alpha untouched).
fn multiply_blend() -> GpuBlendState {
    let c = GpuBlendComponent::new();
    c.set_src_factor(GpuBlendFactor::Zero);
    c.set_dst_factor(GpuBlendFactor::Src);
    c.set_operation(GpuBlendOperation::Add);
    let a = GpuBlendComponent::new();
    a.set_src_factor(GpuBlendFactor::Zero);
    a.set_dst_factor(GpuBlendFactor::One);
    a.set_operation(GpuBlendOperation::Add);
    GpuBlendState::new(&a, &c)
}

fn alpha_blend() -> GpuBlendState {
    let c = GpuBlendComponent::new();
    c.set_src_factor(GpuBlendFactor::SrcAlpha);
    c.set_dst_factor(GpuBlendFactor::OneMinusSrcAlpha);
    c.set_operation(GpuBlendOperation::Add);
    let a = GpuBlendComponent::new();
    a.set_src_factor(GpuBlendFactor::One);
    a.set_dst_factor(GpuBlendFactor::OneMinusSrcAlpha);
    a.set_operation(GpuBlendOperation::Add);
    GpuBlendState::new(&a, &c)
}

impl Post {
    /// `ldr_format`: the canvas view format of the direct output (`RenderConfig::direct_output`); when
    /// set, sky and particles also get LDR variants that tonemap in the fragment shader.
    pub fn new(device: &GpuDevice, canvas_format: GpuTextureFormat, common: &str, bgl0: &GpuBindGroupLayout, bgl0_t: &GpuBindGroupLayout, depth_format: GpuTextureFormat, samples: u32, ldr_format: Option<GpuTextureFormat>, ldr_check: &std::rc::Rc<crate::debug::PipelineSet>) -> Result<Self, String> {
        let module = device.create_shader_module(&GpuShaderModuleDescriptor::new(&crate::renderer::ms_src(include_str!("shaders/post.wgsl"), samples)));
        module.set_label("post.wgsl");
        crate::debug::report_shader_errors(&module, "post.wgsl");

        let frag = gpu_shader_stage::FRAGMENT;
        // the composite vertex shader also reads the scene (lens-flare sun visibility, once per frame)
        let both = gpu_shader_stage::FRAGMENT | gpu_shader_stage::VERTEX;
        let tex_v = |b: u32, vis: u32| {
            let e = GpuBindGroupLayoutEntry::new(b, vis);
            let t = GpuTextureBindingLayout::new();
            t.set_sample_type(GpuTextureSampleType::Float);
            e.set_texture(&t);
            e
        };
        let tex = |b: u32| tex_v(b, frag);
        let samp_v = |vis: u32| {
            let e = GpuBindGroupLayoutEntry::new(1, vis);
            let s = GpuSamplerBindingLayout::new();
            s.set_type(GpuSamplerBindingType::Filtering);
            e.set_sampler(&s);
            e
        };
        let samp = || samp_v(frag);
        let uni_v = |vis: u32| {
            let e = GpuBindGroupLayoutEntry::new(2, vis);
            let b = GpuBufferBindingLayout::new();
            b.set_type(GpuBufferBindingType::Uniform);
            e.set_buffer(&b);
            e
        };
        let uni = || uni_v(frag);
        let bgl_post = device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor::new(&[tex(0), samp(), uni()])).map_err(js_err)?;
        let depth_e = GpuBindGroupLayoutEntry::new(4, frag);
        let dt = GpuTextureBindingLayout::new();
        dt.set_sample_type(GpuTextureSampleType::Depth);
        dt.set_multisampled(samples > 1);
        depth_e.set_texture(&dt);
        let lin_e = GpuBindGroupLayoutEntry::new(5, frag);
        let lt = GpuTextureBindingLayout::new();
        lt.set_sample_type(GpuTextureSampleType::UnfilterableFloat);
        lin_e.set_texture(&lt);
        let dark_e = GpuBindGroupLayoutEntry::new(6, frag);
        dark_e.set_texture(&lt);
        let bgl_comp = device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor::new(&[tex_v(0, both), samp_v(both), uni_v(both), tex(3), depth_e.clone(), dark_e])).map_err(js_err)?;
        let bgl_lin = device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor::new(&[uni(), depth_e])).map_err(js_err)?;
        let layout_lin = device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[JsNullable::wrap(bgl_lin.clone())]));
        let lin_pipeline = fullscreen(device, &module, &layout_lin, "vs_full", "fs_lindepth", GpuColorTargetState::new(LIN_FORMAT), None, "depth-lin")?;
        let bgl_dark = device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor::new(&[uni(), lin_e])).map_err(js_err)?;
        let layout_dark = device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[JsNullable::wrap(bgl_dark.clone())]));
        let dark_pipeline = fullscreen(device, &module, &layout_dark, "vs_full", "fs_depthdark", GpuColorTargetState::new(DARK_FORMAT), None, "depth-dark")?;
        let layout_post = device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[JsNullable::wrap(bgl_post.clone())]));
        let layout_comp = device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[JsNullable::wrap(bgl_comp.clone())]));

        let prefilter = fullscreen(device, &module, &layout_post, "vs_full", "fs_prefilter", GpuColorTargetState::new(HDR_FORMAT), None, "bloom-prefilter")?;
        let down = fullscreen(device, &module, &layout_post, "vs_full", "fs_down", GpuColorTargetState::new(HDR_FORMAT), None, "bloom-down")?;
        let up_t = GpuColorTargetState::new(HDR_FORMAT);
        up_t.set_blend(&additive_blend());
        let up = fullscreen(device, &module, &layout_post, "vs_full", "fs_up", up_t, None, "bloom-up")?;
        let consts = |gamma: bool, fxaa: bool| {
            let o = js_sys::Object::new();
            let _ = js_sys::Reflect::set(&o, &"GAMMA_OUT".into(), &(if gamma { 1.0 } else { 0.0 }).into());
            // no MSAA: anti-aliasing in the composite (RenderSettings::fxaa)
            let _ = js_sys::Reflect::set(&o, &"FXAA".into(), &(if fxaa { 1.0 } else { 0.0 }).into());
            o
        };
        // [plain, FXAA]; the FXAA variants exist only without MSAA
        let mut composite_canvas = [None, None];
        let mut composite_srgb = [None, None];
        for fx in 0..(if samples == 1 { 2 } else { 1 }) {
            let l = if fx == 1 { "-fxaa" } else { "" };
            let fmt = GpuColorTargetState::new(canvas_format);
            composite_canvas[fx] = Some(fullscreen(device, &module, &layout_comp, "vs_composite", "fs_composite", fmt, Some(&consts(true, fx == 1)), &format!("composite{l}"))?);
            let fmt = GpuColorTargetState::new(GpuTextureFormat::Rgba8unormSrgb);
            composite_srgb[fx] = Some(fullscreen(device, &module, &layout_comp, "vs_composite", "fs_composite", fmt, Some(&consts(false, fx == 1)), &format!("composite-rtt{l}"))?);
        }

        // --- sky (opaque pass, far plane, depth less-equal) ---
        let sky_src = crate::renderer::ms_src(&format!("{common}\n{}", include_str!("shaders/sky.wgsl")), samples);
        let sky_module = device.create_shader_module(&GpuShaderModuleDescriptor::new(&sky_src));
        sky_module.set_label("sky.wgsl");
        crate::debug::report_shader_errors(&sky_module, "sky.wgsl");
        let layout_sky = device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[JsNullable::wrap(bgl0.clone())]));
        let ms = GpuMultisampleState::new();
        ms.set_count(samples);
        let vs = GpuVertexState::new(&sky_module);
        vs.set_entry_point("vs_sky");
        let sky = |fmt: GpuTextureFormat, ldr: bool| -> Result<GpuRenderPipeline, String> {
            let fs = GpuFragmentState::new(&sky_module, &[JsNullable::wrap(GpuColorTargetState::new(fmt))]);
            fs.set_entry_point("fs_sky");
            if ldr {
                fs.set_constants(ldr_consts().unchecked_ref());
            }
            let ds = GpuDepthStencilState::new(depth_format);
            ds.set_depth_write_enabled(false);
            ds.set_depth_compare(GpuCompareFunction::LessEqual);
            let d = GpuRenderPipelineDescriptor::new(&layout_sky, &vs);
            d.set_label(if ldr { "sky-ldr" } else { "sky" });
            d.set_fragment(&fs);
            d.set_depth_stencil(&ds);
            d.set_multisample(&ms);
            if ldr {
                return crate::debug::create_pipeline_optional(device, &d, "sky-ldr", ldr_check, crate::renderer::DIRECT_FALLBACK);
            }
            device.create_render_pipeline(&d).map_err(js_err)
        };
        let sky_pipeline = sky(HDR_FORMAT, false)?;
        let sky_ldr = ldr_format.map(|f| sky(f, true)).transpose()?;

        // --- particles (blend pass) ---
        let p_src = crate::renderer::ms_src(&format!("{common}\n{}", include_str!("shaders/particles.wgsl")), samples);
        let p_module = device.create_shader_module(&GpuShaderModuleDescriptor::new(&p_src));
        p_module.set_label("particles.wgsl");
        crate::debug::report_shader_errors(&p_module, "particles.wgsl");
        let pe = GpuBindGroupLayoutEntry::new(0, gpu_shader_stage::VERTEX);
        let pb = GpuBufferBindingLayout::new();
        pb.set_type(GpuBufferBindingType::ReadOnlyStorage);
        pe.set_buffer(&pb);
        let bgl_particles = device.create_bind_group_layout(&GpuBindGroupLayoutDescriptor::new(&[pe])).map_err(js_err)?;
        let layout_p = device.create_pipeline_layout(&GpuPipelineLayoutDescriptor::new(&[
            JsNullable::wrap(bgl0_t.clone()),
            JsNullable::wrap(bgl_particles.clone()),
        ]));
        let particle = |fs_entry: &str, blend: GpuBlendState, label: &str, fmt: GpuTextureFormat, ldr: bool| -> Result<GpuRenderPipeline, String> {
            let vs = GpuVertexState::new(&p_module);
            let blob = fs_entry == "fs_blob";
            vs.set_entry_point(if blob { "vs_blob" } else { "vs_particle" });
            let t = GpuColorTargetState::new(fmt);
            t.set_blend(&blend);
            let fs = GpuFragmentState::new(&p_module, &[JsNullable::wrap(t)]);
            fs.set_entry_point(fs_entry);
            if ldr {
                fs.set_constants(ldr_consts().unchecked_ref());
            }
            let ds = GpuDepthStencilState::new(depth_format);
            ds.set_depth_write_enabled(false);
            // decals project onto whatever the depth holds: no depth test
            ds.set_depth_compare(if blob { GpuCompareFunction::Always } else { GpuCompareFunction::Less });
            let prim = GpuPrimitiveState::new();
            prim.set_cull_mode(GpuCullMode::None);
            let d = GpuRenderPipelineDescriptor::new(&layout_p, &vs);
            d.set_label(label);
            d.set_fragment(&fs);
            d.set_depth_stencil(&ds);
            d.set_multisample(&ms);
            d.set_primitive(&prim);
            if ldr {
                return crate::debug::create_pipeline_optional(device, &d, label, ldr_check, crate::renderer::DIRECT_FALLBACK);
            }
            device.create_render_pipeline(&d).map_err(js_err)
        };
        let particle_additive = particle("fs_additive", additive_blend(), "particles-add", HDR_FORMAT, false)?;
        let particle_alpha = particle("fs_alpha", alpha_blend(), "particles-alpha", HDR_FORMAT, false)?;
        let particle_ldr = match ldr_format {
            Some(f) => Some((particle("fs_additive", additive_blend(), "particles-add-ldr", f, true)?, particle("fs_alpha", alpha_blend(), "particles-alpha-ldr", f, true)?)),
            None => None,
        };
        let blob = particle("fs_blob", multiply_blend(), "blob-decals", HDR_FORMAT, false)?;
        let blob_ldr = match ldr_format {
            Some(f) => Some(particle("fs_blob", multiply_blend(), "blob-decals-ldr", f, true)?),
            None => None,
        };
        let particle_cap = 1024;
        let (particle_buf, particle_group) = Self::make_particle_buf(device, &bgl_particles, particle_cap)?;

        let sd = GpuSamplerDescriptor::new();
        sd.set_mag_filter(GpuFilterMode::Linear);
        sd.set_min_filter(GpuFilterMode::Linear);
        let sampler = device.create_sampler_with_descriptor(&sd);
        Ok(Self {
            sky_pipeline,
            sky_ldr,
            particle_ldr,
            exposure_mul: 1.0,
            grain_frame: 0,
            flare: ([0.0; 4], [0.0; 4]),
            grain_px: 1.0,
            particle_additive,
            particle_alpha,
            blob,
            blob_ldr,
            bgl_particles,
            particle_buf,
            particle_cap,
            particle_group,
            prefilter,
            down,
            up,
            composite_canvas,
            composite_srgb,
            bgl_post,
            bgl_comp,
            bgl_lin,
            lin_pipeline,
            bgl_dark,
            dark_pipeline,
            sampler,
        })
    }

    fn make_particle_buf(device: &GpuDevice, bgl: &GpuBindGroupLayout, cap: u32) -> Result<(GpuBuffer, GpuBindGroup), String> {
        let buf = device
            .create_buffer(&GpuBufferDescriptor::new(cap * std::mem::size_of::<crate::particles::ParticleRaw>() as u32, gpu_buffer_usage::STORAGE | gpu_buffer_usage::COPY_DST))
            .map_err(js_err)?;
        let group = device.create_bind_group(&GpuBindGroupDescriptor::new(&[GpuBindGroupEntry::new_with_gpu_buffer(0, &buf)], bgl));
        Ok((buf, group))
    }

    pub fn ensure_particles(&mut self, device: &GpuDevice, n: u32) -> Result<(), String> {
        if n <= self.particle_cap {
            return Ok(());
        }
        let cap = n.next_power_of_two();
        let (b, g) = Self::make_particle_buf(device, &self.bgl_particles, cap)?;
        self.particle_buf.destroy();
        self.particle_buf = b;
        self.particle_group = g;
        self.particle_cap = cap;
        Ok(())
    }

    /// Creates the targets for a `w` x `h` output.
    pub fn targets(&self, device: &GpuDevice, w: u32, h: u32, depth_format: GpuTextureFormat, samples: u32, bloom: bool, label: &str) -> Result<PostTargets, String> {
        let tex = |fmt: GpuTextureFormat, size: (u32, u32), usage: u32, samples: u32, mips: u32, l: &str| -> Result<GpuTexture, String> {
            let d = GpuTextureDescriptor::new(fmt, &nums(&[size.0.max(1), size.1.max(1)]), usage);
            d.set_sample_count(samples);
            d.set_mip_level_count(mips);
            d.set_label(&format!("{label}:{l}"));
            device.create_texture(&d).map_err(js_err)
        };
        use gpu_texture_usage::{RENDER_ATTACHMENT as RA, TEXTURE_BINDING as TB};
        use gpu_texture_usage::{COPY_DST as CD, COPY_SRC as CS};
        // TEXTURE_BINDING: Hi-Z, water and particles read this frame's depth
        let depth = tex(depth_format, (w, h), RA | TB, samples, 1, "msaa-depth")?.create_view().map_err(js_err)?;
        // COPY_SRC: `frame_probe` reads its centre pixel
        let hdr_tex = tex(HDR_FORMAT, (w, h), RA | TB | CD | CS, 1, 1, "hdr")?;
        let hdr_view = hdr_tex.create_view().map_err(js_err)?;
        // without MSAA the scene is drawn straight into the HDR target
        let msaa = if samples > 1 { tex(HDR_FORMAT, (w, h), RA, samples, 1, "msaa-hdr")?.create_view().map_err(js_err)? } else { hdr_view.clone() };
        // resolve target of the opaque pass when water is visible (refraction + SSR read it); without
        // MSAA the opaque pass draws into it and it is copied into the HDR target
        let scene_tex = tex(HDR_FORMAT, (w, h), RA | TB | CS, 1, 1, "scene-color")?;
        let scene_color = scene_tex.create_view().map_err(js_err)?;
        let chain = self.bloom_chain(device, (w, h), &hdr_view, &depth, bloom, label)?;
        Ok(PostTargets { size: (w, h), msaa, depth, hdr_view, hdr_tex, scene_tex, scene_color, bloom: chain })
    }

    /// Allocates (or drops to the 1x1 placeholder) the bloom chain when `bloom` changed since the
    /// targets were made. Called before `encode`.
    pub fn ensure_bloom(&self, device: &GpuDevice, t: &mut PostTargets, bloom: bool) -> Result<(), String> {
        if t.bloom.on != bloom {
            t.bloom = self.bloom_chain(device, t.size, &t.hdr_view, &t.depth, bloom, "post")?;
        }
        Ok(())
    }

    /// Bloom mip chain, its params and bind groups, and the composite bind group (which binds mip 0).
    /// Off: one 1x1 mip the composite binds but never samples, and no bloom pass runs.
    fn bloom_chain(&self, device: &GpuDevice, (w, h): (u32, u32), hdr_view: &GpuTextureView, depth: &GpuTextureView, on: bool, label: &str) -> Result<BloomChain, String> {
        use gpu_texture_usage::{RENDER_ATTACHMENT as RA, TEXTURE_BINDING as TB};
        // bloom starts at quarter resolution (the glow is soft; half res costs ~4x for no visible gain)
        let (bw, bh) = if on { ((w / 4).max(1), (h / 4).max(1)) } else { (1, 1) };
        let mips = if on { (32 - bw.min(bh).max(1).leading_zeros()).saturating_sub(2).clamp(1, MAX_BLOOM_MIPS) } else { 1 };
        let d = GpuTextureDescriptor::new(HDR_FORMAT, &nums(&[bw, bh]), RA | TB);
        d.set_mip_level_count(mips);
        d.set_label(&format!("{label}:bloom"));
        let bloom = device.create_texture(&d).map_err(js_err)?;
        let mut bloom_views = vec![];
        let mut bloom_sizes = vec![];
        for m in 0..mips {
            let d = GpuTextureViewDescriptor::new();
            d.set_base_mip_level(m);
            d.set_mip_level_count(1);
            bloom_views.push(bloom.create_view_with_descriptor(&d).map_err(js_err)?);
            bloom_sizes.push(((bw >> m).max(1), (bh >> m).max(1)));
        }
        // slots: 0 prefilter, 1..=mips down (index i+1), then ups, last = composite
        let slots = 2 + 2 * mips;
        let params = device
            .create_buffer(&GpuBufferDescriptor::new(slots * SLOT, gpu_buffer_usage::UNIFORM | gpu_buffer_usage::COPY_DST))
            .map_err(js_err)?;
        let slot = |i: u32| {
            let b = GpuBufferBinding::new(&params);
            b.set_offset(i * SLOT);
            b.set_size(std::mem::size_of::<PostParams>() as u32);
            GpuBindGroupEntry::new_with_gpu_buffer_binding(2, &b)
        };
        let group = |src: &GpuTextureView, s: u32| {
            device.create_bind_group(&GpuBindGroupDescriptor::new(
                &[GpuBindGroupEntry::new_with_gpu_texture_view(0, src), GpuBindGroupEntry::new(1, &self.sampler), slot(s)],
                &self.bgl_post,
            ))
        };
        let pre_group = group(hdr_view, 0);
        let down_groups = (0..mips).map(|i| group(&bloom_views[i as usize], 1 + i)).collect();
        let up_groups = (0..mips).map(|i| group(&bloom_views[i as usize], 1 + mips + i)).collect();
        let ld = GpuTextureDescriptor::new(LIN_FORMAT, &nums(&[w.div_ceil(2).max(1), h.div_ceil(2).max(1)]), RA | TB);
        ld.set_label(&format!("{label}:depth-lin"));
        let lin_view = device.create_texture(&ld).map_err(js_err)?.create_view().map_err(js_err)?;
        let dd = GpuTextureDescriptor::new(DARK_FORMAT, &nums(&[w.div_ceil(2).max(1), h.div_ceil(2).max(1)]), RA | TB);
        dd.set_label(&format!("{label}:depth-dark"));
        let dark_view = device.create_texture(&dd).map_err(js_err)?.create_view().map_err(js_err)?;
        let comp_group = device.create_bind_group(&GpuBindGroupDescriptor::new(
            &[
                GpuBindGroupEntry::new_with_gpu_texture_view(0, hdr_view),
                GpuBindGroupEntry::new(1, &self.sampler),
                slot(slots - 1),
                GpuBindGroupEntry::new_with_gpu_texture_view(3, &bloom_views[0]),
                GpuBindGroupEntry::new_with_gpu_texture_view(4, depth),
                GpuBindGroupEntry::new_with_gpu_texture_view(6, &dark_view),
            ],
            &self.bgl_comp,
        ));
        let lin_group = device.create_bind_group(&GpuBindGroupDescriptor::new(&[slot(slots - 1), GpuBindGroupEntry::new_with_gpu_texture_view(4, depth)], &self.bgl_lin));
        let dark_group = device.create_bind_group(&GpuBindGroupDescriptor::new(&[slot(slots - 1), GpuBindGroupEntry::new_with_gpu_texture_view(5, &lin_view)], &self.bgl_dark));
        Ok(BloomChain { on, views: bloom_views, sizes: bloom_sizes, params, pre_group, down_groups, up_groups, comp_group, lin_view, lin_group, dark_view, dark_group })
    }

    /// Bloom + composite into `output` (canvas texture or an sRGB render texture).
    pub fn encode(&self, queue: &GpuQueue, enc: &GpuCommandEncoder, t: &PostTargets, s: &crate::renderer::RenderSettings, near_far: (f32, f32), output: &GpuTextureView, srgb_output: bool, transparent: bool, ts: Option<(GpuRenderPassTimestampWrites, GpuRenderPassTimestampWrites)>, ts_comp: Option<(GpuRenderPassTimestampWrites, GpuRenderPassTimestampWrites)>) -> Result<(), String> {
        let mips = t.bloom.views.len() as u32;
        let slots = 2 + 2 * mips;
        let mut data = vec![0u8; (slots * SLOT) as usize];
        let mut put = |i: u32, p: PostParams| {
            let o = (i * SLOT) as usize;
            data[o..o + std::mem::size_of::<PostParams>()].copy_from_slice(bytemuck::bytes_of(&p));
        };
        let texel = |sz: (u32, u32)| [1.0 / sz.0 as f32, 1.0 / sz.1 as f32];
        let bloom = s.bloom && t.bloom.on && s.debug_view == 0;
        put(0, PostParams { a: [1.0 / t.size.0 as f32, 1.0 / t.size.1 as f32, s.bloom_threshold, s.bloom_knee], ..Default::default() });
        for i in 0..mips {
            let [tx, ty] = texel(t.bloom.sizes[i as usize]);
            put(1 + i, PostParams { a: [tx, ty, 0.0, 0.0], ..Default::default() });
            // larger radius = more weight on the coarse levels
            put(1 + mips + i, PostParams { a: [tx, ty, s.bloom_radius, 0.0], ..Default::default() });
        }
        let dark = if s.debug_view == 0 { s.depth_darkening } else { 0.0 };
        put(
            slots - 1,
            PostParams {
                a: [s.exposure * self.exposure_mul, s.bloom_intensity, dark, s.depth_darkening_radius * t.size.1 as f32 / 1000.0],
                b: [near_far.0, near_far.1, if bloom { 1.0 } else { 0.0 }, s.depth_darkening_range],
                c: [s.vignette, s.saturation, if transparent { 1.0 } else { 0.0 }, t.size.0 as f32 / t.size.1.max(1) as f32],
                d: if s.debug_view == 0 { self.flare.0 } else { [0.0; 4] },
                e: self.flare.1,
                g: {
                    let gr = &s.grade;
                    let on = gr != &Grade::default() && s.debug_view == 0;
                    let [lr, lg, lb] = gr.lift;
                    let [gmr, gmg, gmb] = gr.gamma;
                    let [gnr, gng, gnb] = gr.gain;
                    let [sr, sg, sb] = gr.split_shadows;
                    let [hr, hg, hb] = gr.split_highlights;
                    let [vr, vg, vb] = s.vignette_color;
                    [
                        [gr.temperature, gr.tint, gr.contrast, gr.pivot],
                        [lr, lg, lb, gr.split_balance],
                        [gmr.max(0.01), gmg.max(0.01), gmb.max(0.01), if s.debug_view == 0 { s.grain.max(0.0) } else { 0.0 }],
                        [gnr, gng, gnb, s.grain_size.max(0.5) * self.grain_px],
                        [sr, sg, sb, s.vignette_radius.max(0.0)],
                        [hr, hg, hb, s.vignette_softness.max(0.001)],
                        [vr, vg, vb, s.vignette_roundness.clamp(0.0, 1.0)],
                        [(self.grain_frame % 4096) as f32, if on { 1.0 } else { 0.0 }, gr.saturation.max(0.0), 0.0],
                    ]
                },
            },
        );
        queue.write_buffer_with_u32_and_u8_slice(&t.bloom.params, 0, &data).map_err(js_err)?;

        // ts = the bloom chain (begin on the first pass, end on the last), ts_comp = the composite
        let (ts_begin, ts_end) = match ts {
            Some((b, e)) => (Some(b), Some(e)),
            None => (None, None),
        };
        let first = std::cell::Cell::new(true);
        let n_bloom = if bloom { 2 * mips - 1 } else { 0 };
        let done = std::cell::Cell::new(0u32);
        let lin_ran = std::cell::Cell::new(false);
        let run = |pipeline: &GpuRenderPipeline, group: &GpuBindGroup, target: &GpuTextureView, load: bool, label: &str| -> Result<(), String> {
            let att = GpuRenderPassColorAttachment::new_with_gpu_texture_view(if load { GpuLoadOp::Load } else { GpuLoadOp::Clear }, GpuStoreOp::Store, target);
            att.set_clear_value_gpu_color_dict(&GpuColorDict::new(1.0, 0.0, 0.0, 0.0));
            let d = GpuRenderPassDescriptor::new(&[JsNullable::wrap(att)]);
            d.set_label(label);
            if label == "depth-dark" {
                // inside the composite slot (begins on depth-lin, ends on the composite)
            } else if label == "composite" || label == "depth-lin" {
                // composite slot: begin on the depth-lin pass when it runs, end on the composite
                if let Some((b, e)) = &ts_comp {
                    if label == "depth-lin" {
                        d.set_timestamp_writes(b);
                    } else if lin_ran.get() {
                        d.set_timestamp_writes(e);
                    } else {
                        if let Some(i) = js_sys::Reflect::get(e, &"endOfPassWriteIndex".into()).ok().and_then(|v| v.as_f64()) {
                            b.set_end_of_pass_write_index(i as u32);
                        }
                        d.set_timestamp_writes(b);
                    }
                }
                if label == "depth-lin" {
                    lin_ran.set(true);
                }
            } else {
                let i = done.get();
                done.set(i + 1);
                let last = i + 1 == n_bloom;
                match (first.replace(false), last, &ts_begin, &ts_end) {
                    (true, true, Some(b), Some(e)) => {
                        if let Some(i) = js_sys::Reflect::get(e, &"endOfPassWriteIndex".into()).ok().and_then(|v| v.as_f64()) {
                            b.set_end_of_pass_write_index(i as u32);
                        }
                        d.set_timestamp_writes(b);
                    }
                    (true, _, Some(b), _) => d.set_timestamp_writes(b),
                    (_, true, _, Some(e)) => d.set_timestamp_writes(e),
                    _ => {}
                }
            }
            let pass = enc.begin_render_pass(&d).map_err(js_err)?;
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, Some(group));
            pass.draw(3);
            pass.end();
            Ok(())
        };
        if bloom {
            run(&self.prefilter, &t.bloom.pre_group, &t.bloom.views[0], false, "bloom-prefilter")?;
            for i in 0..mips.saturating_sub(1) {
                run(&self.down, &t.bloom.down_groups[i as usize], &t.bloom.views[i as usize + 1], false, "bloom-down")?;
            }
            for i in (1..mips).rev() {
                run(&self.up, &t.bloom.up_groups[i as usize], &t.bloom.views[i as usize - 1], true, "bloom-up")?;
            }
        }
        if dark > 0.0 {
            run(&self.lin_pipeline, &t.bloom.lin_group, &t.bloom.lin_view, false, "depth-lin")?;
            run(&self.dark_pipeline, &t.bloom.dark_group, &t.bloom.dark_view, false, "depth-dark")?;
        }
        let set = if srgb_output { &self.composite_srgb } else { &self.composite_canvas };
        let comp = if s.fxaa { set[1].as_ref().or(set[0].as_ref()) } else { set[0].as_ref() };
        run(comp.ok_or("no composite pipeline")?, &t.bloom.comp_group, output, false, "composite")
    }
}
