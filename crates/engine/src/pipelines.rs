//! Asynchronous render-pipeline compilation and the record of every pipeline compiled that way.
//!
//! `createRenderPipeline` returns at once, but Chrome's GPU process compiles the pipeline before it runs
//! the next command: a surface shader's 14 pipelines (+ 14 direct output) froze the demo for 1.3 s at the
//! next frame (debug build, Radeon 780M, shader not in Dawn's disk cache). `createRenderPipelineAsync`
//! compiles on Dawn's worker threads instead; the frame loop keeps running and the pipeline is installed
//! at the start of the first frame after it resolved (`Compiler::take_done`). Until then its draws are
//! skipped (the flag the draw code already checks for broken pipelines), and a draw that wanted it is
//! reported once per set: "late pipeline: ..".

use serde::Serialize;
use std::{cell::RefCell, rc::Rc};
use wasm_bindgen::JsCast;
use web_sys::{GpuDevice, GpuRenderPipeline, GpuRenderPipelineDescriptor};

/// Where a finished pipeline goes: a slot of a surface shader's set (`gen` tells a replaced shader's
/// results from the current one's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PipeKey {
    pub surface: u32,
    pub gen: u64,
    pub ldr: bool,
    pub slot: u8,
}

/// One pipeline compiled asynchronously (`pipelines` command).
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Entry {
    pub label: String,
    /// `performance.now()` when requested, and the render frame.
    pub requested_ms: f64,
    pub frame: u64,
    /// Request -> resolved (wall time; pipelines of one set compile in parallel).
    pub compile_ms: Option<f64>,
    /// "pending", "ready", "failed" or "stale" (the shader was replaced before it finished).
    pub state: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

type Inbox = Rc<RefCell<Vec<(usize, Result<GpuRenderPipeline, String>, f64)>>>;

#[derive(Default)]
pub(crate) struct Compiler {
    pub entries: Vec<Entry>,
    keys: Vec<PipeKey>,
    inbox: Inbox,
    /// Sum of `compile_ms` over resolved pipelines (overlapping: not the time the game waited).
    pub total_ms: f64,
    pub late: Vec<String>,
}

pub(crate) fn now_ms() -> f64 {
    web_sys::window().and_then(|w| w.performance()).map(|p| p.now()).unwrap_or(0.0)
}

impl Compiler {
    /// Starts compiling `desc` on Dawn's workers; the result arrives through `take_done`.
    pub fn start(&mut self, device: &GpuDevice, desc: &GpuRenderPipelineDescriptor, label: &str, key: PipeKey, frame: u64) {
        let idx = self.entries.len();
        let t0 = now_ms();
        self.entries.push(Entry { label: label.to_string(), requested_ms: t0, frame, compile_ms: None, state: "pending", error: None });
        self.keys.push(key);
        let promise: js_sys::Promise = device.create_render_pipeline_async(desc).unchecked_into();
        let inbox = self.inbox.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let r = match wasm_bindgen_futures::JsFuture::from(promise).await {
                Ok(p) => Ok(p.unchecked_into::<GpuRenderPipeline>()),
                Err(e) => {
                    // GPUPipelineError: message + reason ("validation" | "internal")
                    let field = |k: &str| js_sys::Reflect::get(&e, &k.into()).ok().and_then(|v| v.as_string()).unwrap_or_default();
                    Err(format!("{} ({})", field("message"), field("reason")))
                }
            };
            inbox.borrow_mut().push((idx, r, now_ms()));
        });
    }

    /// Pipelines resolved since the last call, with their keys (entries updated). `current` says whether a
    /// key still belongs to a live set; stale results are dropped.
    pub fn take_done(&mut self, current: impl Fn(&PipeKey) -> bool) -> Vec<(PipeKey, String, Result<GpuRenderPipeline, String>)> {
        let done: Vec<_> = self.inbox.borrow_mut().drain(..).collect();
        let mut out = Vec::new();
        for (idx, r, t) in done {
            let key = self.keys[idx];
            let e = &mut self.entries[idx];
            let ms = t - e.requested_ms;
            e.compile_ms = Some((ms * 10.0).round() / 10.0);
            self.total_ms += ms;
            if !current(&key) {
                e.state = "stale";
                continue;
            }
            match &r {
                Ok(_) => e.state = "ready",
                Err(m) => {
                    e.state = "failed";
                    e.error = Some(m.clone());
                }
            }
            out.push((key, e.label.clone(), r));
        }
        out
    }
}
