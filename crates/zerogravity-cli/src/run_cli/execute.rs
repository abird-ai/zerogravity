use super::*;

#[cfg(all(
    cache_host,
    feature = "model-qwen35",
    any(feature = "cpu", all(target_os = "linux", feature = "hip"))
))]
mod resident;

#[derive(Clone, Copy, Default)]
pub(super) struct Mode<'a> {
    pub interactive: bool,
    pub offer: bool,
    pub pull: bool,
    pub cache_root: Option<&'a Path>,
    pub host_mib: Option<usize>,
    pub device_mib: Option<usize>,
}

impl Mode<'_> {
    pub fn has_limits(self) -> bool {
        self.host_mib.is_some() || self.device_mib.is_some()
    }
}

pub(super) fn run(request: Request, mode: Mode<'_>, cancellation: &Arc<AtomicBool>) -> Result<()> {
    run_impl(request, devices::discover, mode, cancellation)
}

/// Use the original observation that resolved an exact device selector.
/// Refresh through the same discovery owner if the planner finds it stale.
pub(super) fn run_observed(request: Request, inventory: devices::Inventory) -> Result<()> {
    let mut initial = Some(inventory);
    let cancellation = Arc::new(AtomicBool::new(false));
    run_impl(
        request,
        || initial.take().map_or_else(devices::discover, Ok),
        Mode::default(),
        &cancellation,
    )
}

#[cfg(all(
    test,
    feature = "model-qwen35",
    feature = "cuda",
    not(feature = "qwen35-cuda-qualification"),
    target_os = "linux"
))]
pub(super) fn run_with_discovery(
    request: Request,
    discover: impl FnMut() -> Result<devices::Inventory>,
) -> Result<()> {
    run_impl(
        request,
        discover,
        Mode::default(),
        &Arc::new(AtomicBool::new(false)),
    )
}

fn run_impl(
    mut request: Request,
    mut discover: impl FnMut() -> Result<devices::Inventory>,
    mode: Mode<'_>,
    cancellation: &Arc<AtomicBool>,
) -> Result<()> {
    if cancellation.load(std::sync::atomic::Ordering::Acquire) {
        return Err(Error::State(
            "run cancelled before request admission".into(),
        ));
    }
    zerogravity::run::validate_source_request(&request)?;
    let Entrypoint::Model(id) = &request.entrypoint else {
        request.graph.validate_entrypoint(&request.entrypoint)?;
        return Err(Error::Unsupported(
            "graph run adapter is not qualified; graph validation succeeded, routes remain inert"
                .into(),
        ));
    };
    let i = request
        .graph
        .models
        .iter()
        .position(|m| &m.id == id)
        .ok_or_else(|| bad("direct entrypoint model absent"))?;
    crate::output::emit!(
        Verbose,
        "Requested backend: {}; context {}; max output {}",
        request.backend.label(),
        request.task.context,
        request.task.max_tokens
    );
    let mut inventory = discover()?;
    let _cached_gguf_bytes = super::source::resolve(&mut request, &inventory, mode)?;
    if zerogravity::devices::fresh(&inventory).is_err() {
        inventory = discover()?;
    }
    crate::output::emit!(
        Diagnostic,
        "Observed {} device(s) for routing",
        inventory.devices.len()
    );
    #[cfg(all(
        cache_host,
        feature = "model-qwen35",
        any(feature = "cpu", all(target_os = "linux", feature = "hip"))
    ))]
    if resident::selected(&mut request, i, &inventory, mode, _cached_gguf_bytes)? {
        return resident::run(request, mode, cancellation);
    }
    #[cfg(all(
        feature = "model-qwen35",
        feature = "cache",
        feature = "text",
        target_os = "linux",
        any(feature = "cuda", feature = "hip")
    ))]
    if let Some(backend) =
        super::qwen_source::selected_backend(&request, &request.graph.models[i], &inventory)?
    {
        return super::qwen_source::run(&request, &inventory, backend, mode);
    }
    if mode.has_limits() {
        return Err(Error::Unsupported(
            "--host-mib and --device-mib require a supported resident text route".into(),
        ));
    }
    if request.numerical.as_deref() == Some("native") {
        return Err(Error::Unsupported(
            "native numerical profile requires canonical Qwen ROCm source".into(),
        ));
    }
    if qwen35_cuda::selected(&request.backend, &request.graph.models[i]) {
        if mode.interactive {
            return Err(Error::Unsupported(
                "finite CUDA diagnostic route supports one explicit prompt only".into(),
            ));
        }
        qwen35_cuda::require_route_capability()?;
        return qwen35_cuda::run_route(request, inventory);
    }
    gguf(request, inventory, mode, cancellation)
}
#[cfg(not(all(feature = "cpu", feature = "model-qwen35", feature = "text")))]
fn gguf(_: Request, _: devices::Inventory, _: Mode<'_>, _: &Arc<AtomicBool>) -> Result<()> {
    Err(Error::Unsupported(
        "GGUF run requires compiled features cpu, model-qwen35 and text".into(),
    ))
}
#[cfg(all(feature = "cpu", feature = "model-qwen35", feature = "text"))]
fn gguf(
    request: Request,
    inventory: devices::Inventory,
    mode: Mode<'_>,
    cancellation: &Arc<AtomicBool>,
) -> Result<()> {
    let diagnostic_logits = std::env::var_os("ZEROGRAVITY_DIAGNOSTIC_LOGITS").is_some();
    if diagnostic_logits && request.task.max_tokens > 128 {
        return Err(Error::Limit(
            "CPU diagnostics support up to 128 tokens".into(),
        ));
    }
    let plan = zerogravity::run::cpu::Plan::new_in(request, inventory, mode.cache_root)?;
    if plan.dry_run() {
        println!(
            "{}",
            serde_json::to_string_pretty(plan.decision())
                .map_err(|error| Error::State(error.to_string()))?
        );
        return plan.require_proposal();
    }
    if plan.explain() {
        crate::output::emit!(
            Explicit,
            "{}",
            serde_json::to_string(plan.decision())
                .map_err(|error| Error::State(error.to_string()))?
        );
    }
    let target = plan.decision()["target"]
        .as_str()
        .unwrap_or("model")
        .to_owned();
    if plan.task().teacher_ids.is_some()
        || plan.diagnostics().audit_logits_jsonl.is_some()
        || plan.diagnostics().audit_layers_jsonl.is_some()
        || diagnostic_logits
    {
        if mode.interactive {
            return Err(Error::Unsupported(
                "CPU diagnostics require one explicit prompt".into(),
            ));
        }
        return gguf_diagnostic(plan, &target);
    }
    let alias = plan.model_alias().to_owned();
    let source_label = plan.decision()["source"]
        .as_str()
        .unwrap_or("CPU source")
        .to_owned();
    let task = plan.task().clone();
    #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
    let _signals = crate::signals::CancellationSignals::register(cancellation.clone())?;
    run_text(
        &alias,
        &target,
        "CPU · cpu:0",
        task,
        mode.interactive,
        cancellation,
        |client| {
            crate::output::emit!(Verbose, "Selected CPU source: {source_label}");
            client.load_routes(zerogravity::models::ModelLoadRequest::CpuPlanned(plan))
        },
    )
}

#[cfg(all(
    feature = "model-qwen35",
    any(feature = "cpu", all(target_os = "linux", feature = "hip"))
))]
fn run_text(
    alias: &str,
    target: &str,
    route: &str,
    mut task: Task,
    interactive: bool,
    cancellation: &AtomicBool,
    load: impl FnOnce(
        &zerogravity::Client,
    ) -> zerogravity::service::Operation<Vec<zerogravity::ModelHandle>>,
) -> Result<()> {
    crate::command_host::with_default_service(|client| {
        let models = crate::command_host::wait_operation(load(client), cancellation)?;
        let model = models
            .into_iter()
            .find(|model| model.reference().alias == alias)
            .ok_or_else(|| Error::State("loaded model registration absent".into()))?;
        if cancellation.load(std::sync::atomic::Ordering::Acquire) {
            return Err(Error::State(
                "run cancelled before request admission".into(),
            ));
        }
        crate::output::emit!(Status, "{target} · {route} · context {}", task.context);
        #[cfg(all(feature = "cpu", feature = "hip", target_os = "linux"))]
        if let Ok(snapshot) = model.inspect()
            && let Some(cap) = snapshot.capabilities
        {
            crate::output::windowed_weights(cap.details.memory.as_ref());
        }
        if interactive {
            let generate = |prompt| invoke(&model, prompt, &task, cancellation);
            #[cfg(any(
                windows,
                all(feature = "acquisition", any(target_os = "linux", target_os = "macos"))
            ))]
            {
                super::input::session_cancellable(target, generate, cancellation)
            }
            #[cfg(not(any(
                windows,
                all(feature = "acquisition", any(target_os = "linux", target_os = "macos"))
            )))]
            {
                super::input::session(target, generate)
            }
        } else {
            #[cfg(feature = "cpu")]
            let prompt = super::input::prompt(task.prompt.take(), cancellation)?;
            // input::prepare has already collected non-interactive stdin.
            #[cfg(not(feature = "cpu"))]
            let prompt = task
                .prompt
                .take()
                .ok_or_else(|| bad("missing run prompt"))?;
            invoke(&model, prompt, &task, cancellation)
        }
    })
}

#[cfg(all(feature = "cpu", feature = "model-qwen35", feature = "text"))]
fn gguf_diagnostic(plan: zerogravity::run::cpu::Plan, target: &str) -> Result<()> {
    let prepared = plan.prepare()?;
    crate::output::emit!(
        Status,
        "{} · CPU · cpu:0 · context {}",
        target,
        prepared.task.context
    );
    crate::output::emit!(Verbose, "Selected CPU source: {}", prepared.source_label);
    let options = crate::InferenceOptions {
        prompt: prepared.task.prompt,
        max_tokens: prepared.task.max_tokens,
        raw: prepared.task.raw,
        context: prepared.task.context,
        audit_jsonl: prepared
            .diagnostics
            .audit_logits_jsonl
            .map(|p| p.to_string_lossy().into_owned()),
        audit_layers_jsonl: prepared
            .diagnostics
            .audit_layers_jsonl
            .map(|p| p.to_string_lossy().into_owned()),
        teacher_ids: prepared.task.teacher_ids,
        prefill_chunk: prepared.task.prefill_chunk,
    };
    crate::infer_prepared(&prepared.source_label, prepared.source, options)
}

#[cfg(all(
    feature = "model-qwen35",
    feature = "text",
    any(
        feature = "cpu",
        all(
            feature = "cache",
            target_os = "linux",
            any(feature = "cuda", feature = "hip")
        )
    )
))]
pub(super) fn invoke(
    model: &zerogravity::ModelHandle,
    prompt: String,
    task: &Task,
    cancellation: &std::sync::atomic::AtomicBool,
) -> Result<()> {
    use std::sync::atomic::Ordering;
    use std::task::Poll;
    if cancellation.load(Ordering::Acquire) {
        return Err(Error::State(
            "run cancelled before request admission".into(),
        ));
    }
    let mut stream = model
        .run(prompt)
        .max_tokens(task.max_tokens)
        .chat(!task.raw)
        .max_result_bytes(usize::MAX)
        .submit_blocking()
        .map_err(|error| error.into_core())?;
    crate::output::emit!(
        Progress,
        "zerogravity: request admitted; prefill and generation"
    );
    let mut cancelling = false;
    loop {
        if !cancelling && cancellation.load(Ordering::Acquire) {
            stream.cancel()?;
            cancelling = true;
        }
        match stream.poll_next_timeout(std::time::Duration::from_millis(50)) {
            Poll::Pending => {}
            Poll::Ready(Some(Ok(zerogravity::client::RunEvent::Output(_)))) => {}
            Poll::Ready(Some(Ok(zerogravity::client::RunEvent::Done(result)))) => {
                if result.text().is_empty() && result.usage().reasoning_tokens == task.max_tokens {
                    crate::output::emit!(
                        Warning,
                        "The model used the token limit for reasoning before answering. Increase --max-tokens."
                    );
                }
                println!("{}", result.text());
                crate::output::emit!(
                    Status,
                    "zerogravity: {} generated tokens, {} prompt tokens",
                    result.usage().completion_tokens,
                    result.usage().prompt_tokens
                );
                return Ok(());
            }
            Poll::Ready(Some(Err(error))) => return Err(error.into_core()),
            Poll::Ready(None) => {
                return Err(Error::State(
                    "model worker disconnected before terminal response".into(),
                ));
            }
        }
    }
}
