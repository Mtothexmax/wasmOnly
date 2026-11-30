//! Asynchronous render-pipeline compilation and the record of every pipeline compiled that way.
//!
//! `createRenderPipeline` returns at once, but Chrome's GPU process compiles the pipeline before it runs
//! the next command: a surface shader's 14 pipelines (+ 14 direct output) froze the demo for 1.3 s at the
//! next frame (debug build, Radeon 780M, shader not in Dawn's disk cache). `createRenderPipelineAsync`
//! compiles on Dawn's worker threads instead; the frame loop keeps running and the pipeline is installed
//! at the start of the first frame after it resolved (`Compiler::take_done`). Until then its draws are
//! skipped (the flag the draw code already checks for broken pipelines), and a draw that wanted it is
//! reported once per set: "late pipeline: ..".
//!
//! At most `max_in_flight` (4) compiles run at once, the rest wait in a queue: a PowerVR phone (Android
//! 10, Chrome 158) took 28 s for 14 at once, and once rejected all 28 of a set (14 + 14 direct output, while
//! the driver was failing other pipelines) with "A valid external Instance reference no longer exists.
//! (internal)". A compile rejected with reason "internal" is retried once (queued again at the back).

use serde::Serialize;
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    rc::Rc,
};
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
    /// "queued", "pending", "ready", "failed" or "stale" (the shader was replaced before it finished).
    pub state: &'static str,
    /// Compiles started (2 = retried after an internal error).
    pub attempts: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

type Inbox = Rc<RefCell<Vec<(usize, Result<GpuRenderPipeline, String>, f64)>>>;

pub(crate) struct Compiler {
    pub entries: Vec<Entry>,
    keys: Vec<PipeKey>,
    /// Descriptor per entry until it resolved (kept for a retry).
    descs: Vec<Option<GpuRenderPipelineDescriptor>>,
    queue: VecDeque<usize>,
    in_flight: Rc<Cell<u32>>,
    /// Compiles running at once (the rest queue).
    pub max_in_flight: u32,
    pub retries: u32,
    /// Test switch (page URL `?pipe_fail=1|once`): every result (1) or every first attempt (2) is
    /// replaced by a simulated "(internal)" rejection, as the PowerVR phone reported.
    pub fake_internal: u8,
    inbox: Inbox,
    /// Sum of `compile_ms` over resolved pipelines (overlapping: not the time the game waited).
    pub total_ms: f64,
    pub late: Vec<String>,
}

impl Default for Compiler {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            keys: Vec::new(),
            descs: Vec::new(),
            queue: VecDeque::new(),
            in_flight: Rc::new(Cell::new(0)),
            max_in_flight: 4,
            retries: 0,
            fake_internal: match crate::app::url_param("pipe_fail").as_deref() {
                Some("1") => 1,
                Some("once") => 2,
                _ => 0,
            },
            inbox: Default::default(),
            total_ms: 0.0,
            late: Vec::new(),
        }
    }
}

pub(crate) fn now_ms() -> f64 {
    web_sys::window().and_then(|w| w.performance()).map(|p| p.now()).unwrap_or(0.0)
}

impl Compiler {
    /// Queues `desc` for compiling on Dawn's workers; the result arrives through `take_done`.
    pub fn start(&mut self, device: &GpuDevice, desc: &GpuRenderPipelineDescriptor, label: &str, key: PipeKey, frame: u64) {
        let idx = self.entries.len();
        self.entries.push(Entry { label: label.to_string(), requested_ms: now_ms(), frame, compile_ms: None, state: "queued", attempts: 0, error: None });
        self.keys.push(key);
        self.descs.push(Some(desc.clone()));
        self.queue.push_back(idx);
        self.pump(device);
    }

    /// Compiles queued or running.
    pub fn busy(&self) -> usize {
        self.queue.len() + self.in_flight.get() as usize
    }

    /// Starts queued compiles up to `max_in_flight` (each frame and after every `start`).
    pub fn pump(&mut self, device: &GpuDevice) {
        while self.in_flight.get() < self.max_in_flight.max(1) {
            let Some(idx) = self.queue.pop_front() else { break };
            let Some(desc) = self.descs[idx].clone() else { continue };
            let e = &mut self.entries[idx];
            e.state = "pending";
            e.attempts += 1;
            self.in_flight.set(self.in_flight.get() + 1);
            let promise: js_sys::Promise = device.create_render_pipeline_async(&desc).unchecked_into();
            let (inbox, in_flight) = (self.inbox.clone(), self.in_flight.clone());
            wasm_bindgen_futures::spawn_local(async move {
                let r = match wasm_bindgen_futures::JsFuture::from(promise).await {
                    Ok(p) => Ok(p.unchecked_into::<GpuRenderPipeline>()),
                    Err(e) => {
                        // GPUPipelineError: message + reason ("validation" | "internal")
                        let field = |k: &str| js_sys::Reflect::get(&e, &k.into()).ok().and_then(|v| v.as_string()).unwrap_or_default();
                        Err(format!("{} ({})", field("message"), field("reason")))
                    }
                };
                in_flight.set(in_flight.get().saturating_sub(1));
                inbox.borrow_mut().push((idx, r, now_ms()));
            });
        }
    }

    /// Pipelines resolved since the last call, with their keys (entries updated). `current` says whether a
    /// key still belongs to a live set; stale results are dropped.
    pub fn take_done(&mut self, current: impl Fn(&PipeKey) -> bool) -> Vec<(PipeKey, String, Result<GpuRenderPipeline, String>)> {
        let done: Vec<_> = self.inbox.borrow_mut().drain(..).collect();
        let mut out = Vec::new();
        for (idx, mut r, t) in done {
            let key = self.keys[idx];
            let e = &mut self.entries[idx];
            if self.fake_internal == 1 || (self.fake_internal == 2 && e.attempts < 2) {
                r = Err("simulated: A valid external Instance reference no longer exists. (internal)".into());
            }
            let ms = t - e.requested_ms;
            e.compile_ms = Some((ms * 10.0).round() / 10.0);
            self.total_ms += ms;
            if !current(&key) {
                e.state = "stale";
                self.descs[idx] = None;
                continue;
            }
            // an internal error (not the shader's fault) gets one more try
            if let Err(m) = &r {
                if m.ends_with("(internal)") && e.attempts < 2 {
                    crate::log_warn!("pipeline \"{}\": async compile failed ({m}), retrying", e.label);
                    e.state = "queued";
                    self.retries += 1;
                    self.queue.push_back(idx);
                    continue;
                }
            }
            self.descs[idx] = None;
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
