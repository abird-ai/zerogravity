#![cfg(all(feature = "qwen35-cuda-qualification", target_os = "linux"))]
//! Explicit real-source/GPU suite; never part of default CPU test execution.
//! A fresh 47-token prompt commits frontier 47; frontiers 48–50 consume one cached token each.
//! Historical routing does not admit fresh 48–50-token prompts. The separate
//! ignored fresh-prefill test below admits exactly one initial call for rows 47–50.

use std::{
    future::Future,
    path::{Path, PathBuf},
    pin::pin,
    sync::{Arc, atomic::AtomicBool},
    task::{Context, Poll, Wake, Waker},
    thread,
};
use zerogravity::gpu::cuda::native;
use zerogravity::{
    Error, Result,
    cache::TransferAdmission,
    qwen35_cuda,
    resource_arbiter::{
        AllocationClass, AllocationRequest, PhysicalDeviceKey, ResourceArbiter, ResourceOwner,
    },
};
const MIB: usize = 1024 * 1024;
#[path = "qwen35_cuda/compare.rs"]
mod compare;
#[path = "qwen35_cuda/faults.rs"]
mod faults;
#[path = "qwen35_cuda/host.rs"]
mod fixture_host;
use fixture_host::FixtureHost;
#[path = "support/qwen35_attention.rs"]
mod attention_differential;
#[path = "support/qwen35_gemm.rs"]
mod gemm_differential;
#[path = "qwen35_cuda/oracle.rs"]
mod oracle;
#[path = "support/qwen_cuda_regenerated.rs"]
mod regenerated;
#[allow(dead_code, unused_imports)]
#[path = "support/qwen_text_invocations_reference.rs"]
mod text_invocations_reference;
fn fail(message: impl Into<String>) -> Error {
    Error::State(message.into())
}
fn ensure(ok: bool, message: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(fail(message)) }
}
fn env(name: &str) -> Result<PathBuf> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .ok_or_else(|| fail(format!("required absolute {name}")))
}
fn fresh_reference_cell(root: &Path, rows: usize) -> PathBuf {
    root.join(format!("prefill-{rows}-discovery"))
        .join("observed")
}
fn fresh_reference_prompt(cell: &Path, rows: usize) -> Result<Vec<u32>> {
    oracle::FixedCell::open_fresh(
        cell,
        zerogravity::qwen35::plan::QwenModelVariant::Qwen800M,
        rows,
    )?
    .prompt_ids(rows)
}
struct ThreadWake(thread::Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}
fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(result) => return result,
            Poll::Pending => thread::park(),
        }
    }
}
fn pool_conservation(model: &qwen35_cuda::Model) -> Result<()> {
    let loaded = model.resident();
    let observed = loaded.observation().snapshot()?;
    let resources = loaded.resources();
    let root_bytes = resources.root_initialization_host_bytes / 3;
    ensure(
        observed.root_pool_idle_sets <= observed.root_pool_allocated_sets
            && observed.root_pool_allocated_sets <= resources.root_count
            && observed.root_pool_backing_bytes == observed.root_pool_allocated_sets * root_bytes
            && observed.resident_bytes >= observed.root_pool_backing_bytes,
        "live/idle original backing remains charged inside the whole root bound",
    )
}
async fn matrix(
    model: &Arc<qwen35_cuda::Model>,
    host: &TransferAdmission,
    reference: &Path,
) -> Result<()> {
    for rows in [47, 57, 62, 67, 72] {
        let cell = reference.join(format!("{}-{rows}", model.source_metadata().family));
        let ids = oracle::FixedCell::open(&cell, model.source_profile(), rows)?.prompt_ids(rows)?;
        let mut session = model.session(None).await?;
        for call in 0..8 {
            let before = session.binding();
            let mut callbacks = 0;
            let mut validate = |read: native::TextReadback<'_>| {
                let _reference = host.arbiter.admit(
                    &host.resource,
                    host.owner.clone(),
                    &[AllocationRequest {
                        kind: AllocationClass::Scratch,
                        bytes: (256 * MIB) as u64,
                    }],
                )?;
                callbacks += 1;
                compare::completed(read, &cell, call, rows, model.source_profile())
            };
            let receipt = if call == 0 {
                session.infer_prompt_with(&ids, None, &mut validate).await?
            } else {
                session.infer_next_with(None, &mut validate).await?
            };
            ensure(
                callbacks == 1
                    && receipt.root == session.binding()
                    && receipt.executed_nodes == 255
                    && receipt.native_launches > 0
                    && receipt.root.session() == before.session()
                    && receipt.root.root() == before.root() + 1
                    && receipt.root.frontier() == (rows + call) as u64
                    && receipt.consumed_tokens == if call == 0 { rows } else { 1 },
                "one completed original current-root commit per autoregressive output",
            )?;
            let [issued, retired, queries, waits, pending] = receipt.transfer_retirement;
            let windows = if model.resident().resources().resident_head_bytes != 0 {
                0
            } else {
                (model.source_metadata().vocabulary_size as usize
                    * model.source_metadata().hidden_width
                    * 2)
                .div_ceil(MIB)
            };
            ensure(
                issued == windows
                    && retired == issued
                    && pending == 0
                    && queries >= retired
                    && waits <= retired,
                "actual terminal retirement precedes successful autoregressive publication",
            )?;
            pool_conservation(model)?;
            println!(
                "QWEN35_CUDA_TRANSFER_RETIREMENT_PASS rows={rows} call={call} counts={:?}",
                receipt.transfer_retirement,
            );
            println!(
                "QWEN35_CUDA_NUMERIC_CALL_PASS rows={rows} call={call} dispatches={} finite_certification={:?}",
                receipt.dispatches, receipt.finite_certification
            );
        }
        drop(session);
        pool_conservation(model)?;
        let observed = model.resident().observation().snapshot()?;
        ensure(
            observed.pending_events == 0
                && observed.usable
                && observed.root_pool_allocated_sets <= 4,
            "whole trajectory completes while reusing bounded root backing",
        )?;
    }
    Ok(())
}
async fn lifecycle(model: &Arc<qwen35_cuda::Model>, reference: &Path) -> Result<()> {
    let cell = reference.join(format!("{}-47", model.source_metadata().family));
    let ids = oracle::FixedCell::open(&cell, model.source_profile(), 47)?.prompt_ids(47)?;
    let loaded = model.resident();
    let mut sessions = Vec::with_capacity(8);
    for _ in 0..8 {
        sessions.push(model.session(None).await?);
    }
    for i in 0..8 {
        for j in i + 1..8 {
            ensure(
                sessions[i].binding().session() != sessions[j].binding().session(),
                "eight independent actual SessionAuthority roots",
            )?;
        }
    }
    pool_conservation(model)?;
    let before = loaded.observation().snapshot()?;
    ensure(
        model.session(None).await.is_err(),
        "ninth actual session pressure refused",
    )?;
    let after = loaded.observation().snapshot()?;
    ensure(
        before.resident_bytes == after.resident_bytes && after.pending_events == 0 && after.usable,
        "session pressure leaves healthy physical owners unchanged",
    )?;
    let first = sessions[0].snapshot_empty()?;
    let second = sessions[0].snapshot_empty()?;
    ensure(
        sessions[0].snapshot_empty().is_err(),
        "third actual snapshot pressure refused",
    )?;
    let left = sessions[0]
        .prepare_prompt_with(&ids, None, |_| Ok(()))
        .await?;
    let right = sessions[0]
        .prepare_prompt_with(&ids, None, |_| Ok(()))
        .await?;
    ensure(
        sessions[0]
            .prepare_prompt_with(&ids, None, |_| Ok(()))
            .await
            .is_err(),
        "third actual Pending pressure refused",
    )?;
    let receipt = sessions[0].commit(right, None)?;
    ensure(
        receipt.root == sessions[0].binding(),
        "actual ready proposal committed",
    )?;
    ensure(
        sessions[0].commit(left, None).is_err(),
        "actual completed sibling proposal stale after commit",
    )?;
    sessions[0].restore_empty(&first, None)?;
    ensure(
        sessions[0].binding().frontier() == 0,
        "original empty restore",
    )?;
    let pending = sessions[0]
        .prepare_prompt_with(&ids, None, |_| Ok(()))
        .await?;
    sessions[0].restore_empty(&second, None)?;
    ensure(
        sessions[0].commit(pending, None).is_err(),
        "actual completed proposal stale after restore",
    )?;
    drop(first);
    drop(second);
    let cancelled = AtomicBool::new(true);
    let root = sessions[0].binding();
    ensure(
        sessions[0]
            .infer_prompt(&ids, Some(&cancelled))
            .await
            .is_err()
            && sessions[0].binding() == root,
        "pre-cancellation cannot publish or change original root",
    )?;
    for session in &mut sessions {
        let receipt = session.infer_prompt(&ids, None).await?;
        ensure(
            receipt.root == session.binding() && receipt.root.frontier() == 47,
            "all eight real roots advance independently",
        )?;
    }
    drop(sessions);
    pool_conservation(model)?;
    let observed = loaded.observation().snapshot()?;
    ensure(
        observed.usable && observed.pending_events == 0,
        "healthy survivor after pressure/stale/restore/cancellation",
    )?;
    println!(
        "QWEN35_CUDA_LIFECYCLE_PASS actual_sessions=8 independent_roots=true ninth_refused=true pending_limit=2 snapshot_limit=2 stale_commit_restore=refused precancel_no_publish=true survivors=8"
    );
    Ok(())
}

#[test]
#[ignore = "explicit original CUDA physical qualification; separate fresh owned process before model scopes"]
fn finite_batch_transport_and_state_ownership() -> Result<()> {
    ensure(
        !cfg!(debug_assertions),
        "release finite physical scope only",
    )?;
    let arbiter = ResourceArbiter::process_shared();
    let resource = PhysicalDeviceKey::new("host", "zerogravity-serve-cpu")?;
    arbiter.register(resource.clone(), (4096 * MIB) as u64)?;
    let owner = ResourceOwner::new("qwen35-cuda-physical", "whole-matrix")?;
    let device =
        zerogravity::gpu::Device::cuda(0).map_err(|e| fail(format!("actual CUDA device: {e}")))?;
    let finite_cases = block_on(native::qualify_bf16_finite_cohorts(
        device, &resource, owner,
    ))?;
    ensure(
        finite_cases == 301,
        "unchanged complete finite physical case count",
    )?;
    println!(
        "FINITE_COHORT_PHYSICAL_PASS cases={finite_cases} all_slots=true finite_nonfinite=true sticky=true poison_tails=true original_completion=true"
    );
    Ok(())
}

#[test]
#[ignore = "explicit real approved source/native artifacts, release CUDA, owned isolated process only"]
fn source_model_state_and_output_agreement() -> Result<()> {
    ensure(!cfg!(debug_assertions), "release physical matrix only")?;
    let source = env("ZG_QWEN35_MODEL_DIR")?;
    let bundle = env("ZG_QWEN35_CUDA_KERNEL_DIR")?;
    let reference = env("ZG_QWEN35_REFERENCE_DIR")?;
    let host = FixtureHost::new(ResourceOwner::new("qwen35-cuda-physical", "whole-matrix")?)?;
    let device =
        zerogravity::gpu::Device::cuda(0).map_err(|e| fail(format!("actual CUDA device: {e}")))?;
    let model = block_on(qwen35_cuda::qualification::load(
        device,
        &source,
        &bundle,
        &host,
        qwen35_cuda::PROVIDER_MIB * MIB,
        None,
    ))?;
    println!(
        "QWEN35_CUDA_RESOURCE_SOURCE_BOUND {:?}",
        model.resident().resources()
    );
    let observation = model.resident().observation();
    let observed = observation.snapshot()?;
    ensure(
        observed.provider_capacity_bytes == qwen35_cuda::PROVIDER_MIB * MIB
            && observed.resident_bytes <= qwen35_cuda::PROVIDER_MIB * MIB
            && model.resident().resources().host_upper_bytes as u64
                <= fixture_host::declared_limit(&host)?
            && observed.usable
            && observed.pending_events == 0,
        "actual configured provider load",
    )?;
    let physical = host.arbiter.snapshot(&observed.physical_key)?;
    ensure(
        physical.limit == (5120 * MIB) as u64 && physical.reserved <= physical.limit,
        "actual5GiB physical admission",
    )?;
    ensure(
        model.resident().resources().resident_head_bytes
            == model.source_metadata().vocabulary_size as usize
                * model.source_metadata().hidden_width
                * 2,
        "actual source-shaped full head selected within configured allowance",
    )?;
    let family = model.source_metadata().family;
    let result = block_on(async {
        matrix(&model, &host, &reference).await?;
        lifecycle(&model, &reference).await
    });
    if let Err(error) = &result {
        eprintln!("QWEN35_CUDA_EXECUTION_FAILURE {error:?}");
    }
    let closed = block_on(model.resident().clone().close(None));
    if let Err(error) = &closed {
        eprintln!("QWEN35_CUDA_CLOSE_FAILURE {error:?}");
    }
    drop(model);
    let retired = observation.snapshot()?;
    drop(observation); // Release the service's prepaid physical envelope too.
    ensure(
        retired.resident_bytes == 0
            && retired.pending_events == 0
            && retired.root_pool_allocated_sets == 0
            && retired.root_pool_backing_bytes == 0,
        "actual whole-model native retirement",
    )?;
    let physical_retired = host.arbiter.snapshot(&retired.physical_key)?.reserved;
    let host_retired = host.arbiter.snapshot(&host.resource)?.reserved;
    println!("QWEN35_CUDA_FINAL_RESERVATIONS physical={physical_retired} host={host_retired}");
    ensure(
        retired.backend_device_reserved_bytes == (512 * MIB) as u64
            && retired.backend_host_reserved_bytes == (384 * MIB) as u64
            && physical_retired == retired.backend_device_reserved_bytes
            && host
                .arbiter
                .snapshot(&retired.physical_key)?
                .active_models
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                == ["backend/cuda"],
        "actual final host/provider/physical conservation",
    )?;
    host.require_final(retired.backend_host_reserved_bytes)?;
    closed?;
    result?;
    println!(
        "QWEN35_CUDA_WHOLE_MATRIX_PASS model={family} prompts=47,57,62,67,72 calls=40 native_performance_qualified=false"
    );
    Ok(())
}

#[test]
fn fresh_reference_cells_open_when_configured() -> Result<()> {
    let Some(root) = std::env::var_os("ZG_QWEN35_FRESH_REFERENCE_ROOT") else {
        return Ok(());
    };
    let root = PathBuf::from(root);
    ensure(
        root.is_absolute(),
        "absolute ZG_QWEN35_FRESH_REFERENCE_ROOT",
    )?;
    for rows in [47, 48, 49, 50] {
        let cell = oracle::FixedCell::open_fresh(
            &fresh_reference_cell(&root, rows),
            zerogravity::qwen35::plan::QwenModelVariant::Qwen800M,
            rows,
        )?;
        cell.json("trajectory-validation.json", 16 * MIB)?;
        cell.json("plain/all42/report.json", 8 * MIB)?;
        cell.json("plain/worker-report.json", 16 * MIB)?;
        cell.json("plain/result.json", MIB)?;
        fresh_reference_prompt(&fresh_reference_cell(&root, rows), rows)?;
    }
    Ok(())
}

#[test]
#[ignore = "explicit qualification-only fresh-prefill 47-50, release CUDA, owned isolated process only"]
fn fresh_prefill_state_logits_root_and_cleanup_agreement() -> Result<()> {
    ensure(!cfg!(debug_assertions), "release physical matrix only")?;
    let source = env("ZG_QWEN35_MODEL_DIR")?;
    let bundle = env("ZG_QWEN35_CUDA_KERNEL_DIR")?;
    let reference = env("ZG_QWEN35_FRESH_REFERENCE_ROOT")?;
    let host = FixtureHost::new(ResourceOwner::new(
        "qwen35-cuda-fresh-prefill",
        "four-scopes-one-call",
    )?)?;
    let device =
        zerogravity::gpu::Device::cuda(0).map_err(|e| fail(format!("actual CUDA device: {e}")))?;
    let model = block_on(qwen35_cuda::qualification::load_fresh_prefill(
        device,
        &source,
        &bundle,
        &host,
        qwen35_cuda::PROVIDER_MIB * MIB,
        None,
    ))?;
    let observation = model.resident().observation();
    let result: Result<()> = block_on(async {
        for rows in [47, 48, 49, 50] {
            let cell = fresh_reference_cell(&reference, rows);
            let ids = fresh_reference_prompt(&cell, rows)?;
            let mut session = model.session(None).await?;
            let before = session.binding();
            let mut callbacks = 0;
            let receipt = session
                .infer_prompt_with(&ids, None, |read| {
                    callbacks += 1;
                    compare::completed_fresh(read, &cell, 0, rows, model.source_profile())
                })
                .await?;
            ensure(
                callbacks == 1
                    && receipt.root == session.binding()
                    && receipt.root.session() == before.session()
                    && receipt.root.root() == before.root() + 1
                    && receipt.root.frontier() == rows as u64
                    && receipt.consumed_tokens == rows
                    && receipt.executed_nodes == 255
                    && receipt.native_launches > 0,
                "exactly one fresh output preserves the reusable root/state/logit comparison",
            )?;
            pool_conservation(&model)?;
        }
        Ok(())
    });
    if let Err(error) = &result {
        eprintln!("QWEN35_CUDA_FRESH_PREFILL_FAILURE {error:?}");
    }
    let closed = block_on(model.resident().clone().close(None));
    drop(model);
    let retired = observation.snapshot()?;
    drop(observation);
    ensure(
        retired.resident_bytes == 0
            && retired.pending_events == 0
            && retired.root_pool_allocated_sets == 0
            && retired.root_pool_backing_bytes == 0,
        "fresh-prefill whole-model native retirement",
    )?;
    let physical_retired = host.arbiter.snapshot(&retired.physical_key)?.reserved;
    ensure(
        retired.backend_device_reserved_bytes == (512 * MIB) as u64
            && retired.backend_host_reserved_bytes == (384 * MIB) as u64
            && physical_retired == retired.backend_device_reserved_bytes
            && host
                .arbiter
                .snapshot(&retired.physical_key)?
                .active_models
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                == ["backend/cuda"],
        "fresh-prefill final host/provider/physical conservation",
    )?;
    host.require_final(retired.backend_host_reserved_bytes)?;
    closed?;
    result?;
    println!("QWEN35_CUDA_FRESH_PREFILL_PASS prompts=47,48,49,50 calls=4 decode=false");
    Ok(())
}

#[test]
#[ignore = "phase 1: fresh release CUDA process captures authenticated historical reference evidence, then exits"]
fn forward_prefill47_decode48_to50_capture_reference_evidence() -> Result<()> {
    ensure(!cfg!(debug_assertions), "release physical matrix only")?;
    let source = env("ZG_QWEN35_MODEL_DIR")?;
    let bundle = env("ZG_QWEN35_CUDA_KERNEL_DIR")?;
    let evidence = env("ZG_QWEN35_FORWARD_PARITY_EVIDENCE")?;
    let device =
        zerogravity::gpu::Device::cuda(0).map_err(|e| fail(format!("actual CUDA device: {e}")))?;
    let receipt = block_on(
        qwen35_cuda::forward_parity::capture_current_source_prefill47_decode48_to50_evidence(
            device, &source, &bundle, &evidence, None,
        ),
    )?;
    let digest = receipt
        .sha256
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    println!(
        "QWEN35_FORWARD_CUDA_PREFILL47_DECODE48_50_REFERENCE_EVIDENCE_PASS sha256={digest} windows={} retired_windows={}",
        receipt.close.source_weight_windows, receipt.close.retirement_source_weight_windows,
    );
    Ok(())
}

#[test]
#[ignore = "phase 2: fresh release CUDA process independently loads the forward path and compares host evidence"]
fn forward_prefill47_decode48_to50_compare_reference_evidence() -> Result<()> {
    ensure(!cfg!(debug_assertions), "release physical matrix only")?;
    ensure(
        std::env::var_os("ZG_QWEN35_FORWARD_PARITY_FA2_LIBRARY").is_none(),
        "ZG_QWEN35_FORWARD_PARITY_FA2_LIBRARY is a script-only alias; use ZEROGRAVITY_FLASH_ATTN_LIBRARY for this test",
    )?;
    let source = env("ZG_QWEN35_MODEL_DIR")?;
    let evidence = env("ZG_QWEN35_FORWARD_PARITY_EVIDENCE")?;
    let expected = std::env::var("ZG_QWEN35_FORWARD_PARITY_EXPECTED_SHA256")
        .map_err(|_| fail("ZG_QWEN35_FORWARD_PARITY_EXPECTED_SHA256 required"))
        .and_then(|value| qwen35_cuda::forward_parity::parse_evidence_sha256(&value))?;
    let device =
        zerogravity::gpu::Device::cuda(0).map_err(|e| fail(format!("actual CUDA device: {e}")))?;
    let receipt = block_on(
        qwen35_cuda::forward_parity::compare_current_source_prefill47_decode48_to50_evidence(
            device, &source, &evidence, expected, None,
        ),
    )?;
    receipt.require_exact()?;
    let digest = receipt
        .sha256
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    // Configuration labels, not observations of individual provider launches.
    let prefill = if std::env::var_os("ZEROGRAVITY_FLASH_ATTN_LIBRARY").is_some() {
        "fa2-v3"
    } else {
        "builtin"
    };
    let decode = if std::env::var_os("ZEROGRAVITY_FLASHINFER_LIBRARY").is_some() {
        "flashinfer-mma-v3"
    } else {
        "builtin"
    };
    println!(
        "QWEN35_FORWARD_CUDA_PREFILL47_DECODE48_50_PARITY_PASS steps={} configured_prefill={prefill} configured_decode={decode} exact=true autoregressive_feedback=true two_process=true evidence_sha256={digest}",
        receipt.parity.steps.len()
    );
    Ok(())
}

#[test]
#[ignore = "fresh owned isolated release process per deliberate cached fault"]
fn decode_fault_retains_unfinished_work() -> Result<()> {
    faults::run()
}
