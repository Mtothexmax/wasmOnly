//! GPU A/B run: cycles render-setting variants one after another without a reload, measures each
//! (GPU timestamps per pass + frame interval) and shows a result table on screen. Meant for devices
//! without DevTools (a phone through a tunnel): a game puts a button on its pause menu that calls
//! `ctx.gpu_ab.start(..)`; API `gpu_ab {start: true}`.
//!
//! Each variant: its settings are applied every frame on top of the values the touched keys had when
//! the run started (so the game cannot change them meanwhile), the run waits until no pipeline is
//! compiling plus `warm_ms`, then measures `measure_ms`. At the end every touched key is restored.

use serde_json::{json, Map, Value};

pub struct GpuAb {
    running: bool,
    variants: Vec<(String, Map<String, Value>)>,
    /// Values of every touched key at the start.
    base: Map<String, Value>,
    idx: usize,
    phase_start: f64,
    measuring: bool,
    last_gpu_sample: u32,
    gpu: Vec<[f32; 6]>, // frame, opaque, blend, post, shadow, fade
    intervals: Vec<f32>,
    pub warm_ms: f64,
    pub measure_ms: f64,
    pub results: Vec<Value>,
    shown: String,
    /// Freeze the simulation during the run (default true: the hero stands still, nothing attacks,
    /// every variant sees the same frame). Restored at the end.
    pub pause_sim: bool,
    /// `time.paused` before the run (`Some` while the run holds it).
    prev_paused: Option<bool>,
}

impl Default for GpuAb {
    fn default() -> Self {
        Self {
            running: false,
            variants: Vec::new(),
            base: Map::new(),
            idx: 0,
            phase_start: 0.0,
            measuring: false,
            last_gpu_sample: 0,
            gpu: Vec::new(),
            intervals: Vec::new(),
            warm_ms: 1500.0,
            measure_ms: 4000.0,
            results: Vec::new(),
            shown: String::new(),
            pause_sim: true,
            prev_paused: None,
        }
    }
}

/// The default variants: one cost each, then everything cheap at once.
pub fn default_variants() -> Vec<(String, Value)> {
    vec![
        ("baseline".into(), json!({})),
        ("no lighting (debug_view 5)".into(), json!({"debug_view": 5})),
        ("pbr_lean".into(), json!({"pbr_lean": true})),
        ("anisotropy 1".into(), json!({"anisotropy": 1})),
        ("no shadows".into(), json!({"shadows": false})),
        ("shadow dither".into(), json!({"shadow_dither": true})),
        ("shadows baked".into(), json!({"shadow_mode": "baked"})),
        ("shadows baked 4 taps".into(), json!({"shadow_mode": "baked", "shadow_bake_taps": 4})),
        ("shadows baked texel".into(), json!({"shadow_mode": "baked", "shadow_bake_taps": 0})),
        ("shadows baked 1024".into(), json!({"shadow_mode": "baked", "shadow_map_size": 1024})),
        ("shadows blob only".into(), json!({"shadow_mode": "blob"})),
        ("no fog".into(), json!({"fog_density": 0.0})),
        ("no depth prepass".into(), json!({"depth_prepass": false})),
        ("no water SSR".into(), json!({"water_ssr": false})),
        ("no water refraction + caustics".into(), json!({"water_refraction": 0.0, "water_caustics": 0.0})),
        ("no particles".into(), json!({"particles": false})),
        ("no bloom + depth darkening".into(), json!({"bloom": false, "depth_darkening": 0.0})),
        ("all cheap".into(), json!({"pbr_lean": true, "anisotropy": 1, "depth_prepass": false, "water_ssr": false, "water_refraction": 0.0, "water_caustics": 0.0})),
        // drift check: a GPU that changes its clock (or a scene that changed) shows here
        ("baseline again".into(), json!({})),
    ]
}

fn median(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn r1(x: f32) -> f64 {
    (x as f64 * 10.0).round() / 10.0
}

impl GpuAb {
    pub fn running(&self) -> bool {
        self.running
    }

    /// Starts a run (`variants`: `None` = [`default_variants`]). Unknown setting names are an error.
    pub fn start(&mut self, renderer: &crate::renderer::Renderer, variants: Option<Vec<(String, Value)>>) -> Result<(), String> {
        let variants = variants.unwrap_or_else(default_variants);
        let cur = json!(renderer.settings);
        let mut base = Map::new();
        let mut list = Vec::new();
        for (name, v) in variants {
            let m = v.as_object().cloned().ok_or_else(|| format!("gpu_ab variant '{name}': settings must be an object"))?;
            let mut probe = renderer.settings.clone();
            crate::debug::apply_render_settings(&mut probe, &m).map_err(|e| format!("gpu_ab variant '{name}': {e}"))?;
            for k in m.keys() {
                base.insert(k.clone(), cur[k].clone());
            }
            list.push((name, m));
        }
        if list.is_empty() {
            return Err("gpu_ab: no variants".into());
        }
        *self = GpuAb { warm_ms: self.warm_ms, measure_ms: self.measure_ms, pause_sim: self.pause_sim, prev_paused: self.prev_paused, ..Default::default() };
        self.variants = list;
        self.base = base;
        self.running = true;
        self.phase_start = crate::log::now_ms();
        crate::log_info!("gpu A/B: {} variants, {} ms warm-up + {} ms each", self.variants.len(), self.warm_ms, self.measure_ms);
        Ok(())
    }

    /// Stops a run and restores the settings.
    pub fn stop(&mut self, renderer: &mut crate::renderer::Renderer) {
        if self.running {
            let _ = crate::debug::apply_render_settings(&mut renderer.settings, &self.base);
            self.running = false;
            crate::log_info!("gpu A/B: stopped after {} of {} variants", self.results.len(), self.variants.len());
        }
    }

    fn settings_for(&self, i: usize) -> Map<String, Value> {
        let mut m = self.base.clone();
        for (k, v) in &self.variants[i].1 {
            m.insert(k.clone(), v.clone());
        }
        m
    }

    /// Once per frame before rendering: applies the current variant, collects samples, advances.
    pub(crate) fn tick(&mut self, ctx_renderer: &mut crate::renderer::Renderer, ui: &mut crate::ui::Ui, debug: &mut crate::debugmode::DebugMode, time: &mut crate::app::Time, frame_ms: f32) {
        let (step, frame) = (time.step, time.frame);
        if !self.running {
            if let Some(p) = self.prev_paused.take() {
                time.paused = p;
            }
            return;
        }
        if self.pause_sim {
            if self.prev_paused.is_none() {
                self.prev_paused = Some(time.paused);
            }
            time.paused = true;
        }
        let now = crate::log::now_ms();
        let _ = crate::debug::apply_render_settings(&mut ctx_renderer.settings, &self.settings_for(self.idx));
        let g = ctx_renderer.stats.gpu_ms.filter(|g| g.samples > 0);
        if !self.measuring {
            if ctx_renderer.pipelines_pending() > 0 {
                self.phase_start = now; // warm-up starts once every pipeline is ready
            } else if now - self.phase_start >= self.warm_ms {
                self.measuring = true;
                self.phase_start = now;
                self.gpu.clear();
                self.intervals.clear();
                self.last_gpu_sample = g.map_or(0, |g| g.samples);
            }
        } else {
            self.intervals.push(frame_ms);
            if let Some(g) = g.filter(|g| g.samples != self.last_gpu_sample) {
                self.last_gpu_sample = g.samples;
                self.gpu.push([if g.frame > 0.0 { g.frame } else { g.total }, g.opaque, g.blend, g.post, g.shadow, g.fade]);
            }
            if now - self.phase_start >= self.measure_ms {
                let col = |i: usize| median(self.gpu.iter().map(|s| s[i]).collect());
                let (name, settings) = &self.variants[self.idx];
                let r = json!({
                    "name": name, "settings": settings,
                    "gpu_samples": self.gpu.len(), "frames": self.intervals.len(),
                    "frame_interval_ms": r1(median(self.intervals.clone())),
                    "gpu_frame": r1(col(0)), "opaque": r1(col(1)), "blend": r1(col(2)), "post": r1(col(3)), "shadow": r1(col(4)), "fade": r1(col(5)),
                });
                crate::log_info!("gpu A/B {}/{}: {r}", self.idx + 1, self.variants.len());
                self.results.push(r);
                self.idx += 1;
                self.measuring = false;
                self.phase_start = now;
                if self.idx >= self.variants.len() {
                    let _ = crate::debug::apply_render_settings(&mut ctx_renderer.settings, &self.base);
                    self.running = false;
                    let summary = json!({"kind": "gpu_ab", "render": ctx_renderer.render_size(), "canvas": ctx_renderer.size(), "results": self.results});
                    crate::log_info!("gpu A/B result: {summary}");
                    debug.record_event(now, step, frame, summary);
                    if let Some(p) = self.prev_paused.take() {
                        time.paused = p;
                    }
                }
            }
        }
        self.show(ui);
    }

    fn show(&mut self, ui: &mut crate::ui::Ui) {
        let base = self.results.first().and_then(|r| r["gpu_frame"].as_f64()).unwrap_or(0.0);
        let mut rows = String::new();
        for r in &self.results {
            let f = r["gpu_frame"].as_f64().unwrap_or(0.0);
            let d = if base > 0.0 && r["name"] != "baseline" { format!("{:+.0}%", (f / base - 1.0) * 100.0) } else { String::new() };
            rows += &format!(
                "<tr><td style='text-align:left'>{}</td><td><b>{:.1}</b></td><td>{d}</td><td>{:.1}</td><td>{:.1}</td><td>{:.1}</td><td>{:.1}</td><td>{:.0}</td></tr>",
                r["name"].as_str().unwrap_or(""),
                f,
                r["opaque"].as_f64().unwrap_or(0.0),
                r["blend"].as_f64().unwrap_or(0.0),
                r["post"].as_f64().unwrap_or(0.0),
                r["shadow"].as_f64().unwrap_or(0.0),
                r["frame_interval_ms"].as_f64().unwrap_or(0.0),
            );
        }
        let head = if self.running {
            format!(
                "GPU A/B {}/{}: {} ({})",
                self.idx + 1,
                self.variants.len(),
                self.variants[self.idx].0,
                if self.measuring { "measuring" } else { "warming up" }
            )
        } else {
            "GPU A/B done (also in the log)".to_string()
        };
        let close = if self.running { "" } else { "<div style='margin-top:6px'><button onclick='this.closest(\"#gpu-ab\").remove()' style='font:600 14px system-ui;padding:6px 16px;pointer-events:auto'>Close</button></div>" };
        let html = format!(
            "<div id='gpu-ab' style='position:fixed;right:8px;top:8px;z-index:90;max-width:96vw;max-height:90vh;overflow:auto;pointer-events:auto;\
             background:rgba(8,12,20,.88);color:#e8eef8;font:12px/1.35 ui-monospace,monospace;padding:8px 10px;border-radius:8px'>\
             <div style='font-weight:700;margin-bottom:4px'>{head}</div>\
             <table style='border-collapse:collapse;text-align:right' cellpadding='2'><tr style='opacity:.7'><th style='text-align:left'>variant</th><th>gpu ms</th><th></th>\
             <th>opaque</th><th>blend</th><th>post</th><th>shadow</th><th>frame ms</th></tr>{rows}</table>{close}</div>"
        );
        if html != self.shown {
            ui.set("gpu-ab", &html);
            self.shown = html;
        }
    }

    pub fn describe(&self) -> Value {
        json!({
            "running": self.running,
            "variant": self.variants.get(self.idx).map(|v| v.0.clone()),
            "index": self.idx,
            "count": self.variants.len(),
            "measuring": self.measuring,
            "warm_ms": self.warm_ms,
            "measure_ms": self.measure_ms,
            "pause_sim": self.pause_sim,
            "results": self.results,
        })
    }
}
