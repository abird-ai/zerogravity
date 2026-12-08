//! One joined host-only preparation worker; one outstanding distinct window.
use super::*;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::{self, JoinHandle};

struct Job {
    matrix: Bf16MatrixSource,
    region: Region,
    preparation: Preparation,
    retired: RetiredBuffers,
    boundary: Option<Arc<PendingWindow>>,
}

pub(super) struct HostPrefetch {
    jobs: Option<SyncSender<Job>>,
    results: Receiver<Result<PendingWindow>>,
    worker: Option<JoinHandle<()>>,
    cancelled: Arc<AtomicBool>,
    stack: Option<WindowWorkspace>,
}

impl HostPrefetch {
    #[cfg(feature = "hip-source")]
    pub(super) fn start(source: &VerifiedTensorSource) -> Result<Option<Self>> {
        let stack = match source.reserve_workspace(layout::WINDOW) {
            Ok(stack) => stack,
            Err(Error::Resource(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let (jobs, incoming) = sync_channel::<Job>(1);
        let (outgoing, results) = sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let stop = cancelled.clone();
        let worker = match thread::Builder::new()
            .name("resident-weight-prefetch".into())
            .stack_size(layout::WINDOW)
            .spawn(move || {
                while let Ok(job) = incoming.recv() {
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    let result = job.preparation.prepare(
                        &job.matrix,
                        job.region,
                        Some(&stop),
                        job.retired,
                        job.boundary.as_ref().map(|p| &p.window),
                    );
                    // Release the immutable predecessor before publishing the
                    // next owner; after its barrier the caller can recycle it.
                    drop(job.boundary);
                    if outgoing.send(result).is_err() {
                        break;
                    }
                }
            }) {
            Ok(worker) => worker,
            // A worker that never started has no outstanding physical work.
            Err(_) => return Ok(None),
        };
        Ok(Some(Self {
            jobs: Some(jobs),
            results,
            worker: Some(worker),
            cancelled,
            stack: Some(stack),
        }))
    }

    #[cfg(feature = "hip-source")]
    pub(super) fn available(&self) -> bool {
        self.jobs.is_some()
    }

    pub(super) fn submit(
        &mut self,
        matrix: Bf16MatrixSource,
        region: Region,
        preparation: Preparation,
        retired: RetiredBuffers,
        boundary: Option<Arc<PendingWindow>>,
    ) -> Result<Flight<'_>> {
        self.jobs
            .as_ref()
            .ok_or_else(|| Error::State("resident prefetch worker closed".into()))?
            .send(Job {
                matrix,
                region,
                preparation,
                retired,
                boundary,
            })
            .map_err(|_| Error::State("resident prefetch worker exited".into()))?;
        Ok(Flight {
            owner: self,
            pending: true,
        })
    }

    pub(super) fn close(&mut self) -> Result<()> {
        self.cancelled.store(true, Ordering::Release);
        drop(self.jobs.take());
        let joined = self.worker.take().map_or(Ok(()), |worker| {
            worker
                .join()
                .map_err(|_| Error::State("resident prefetch worker panicked".into()))
        });
        // A cancelled flight can leave one unconsumed prepared result. It
        // never reached the actor and may be dropped after the worker joins.
        while let Ok(result) = self.results.try_recv() {
            drop(result);
        }
        drop(self.stack.take());
        joined
    }

    #[cfg(feature = "hip-source")]
    pub(super) fn finish(mut self) -> Result<()> {
        self.close()
    }
}

impl Drop for HostPrefetch {
    fn drop(&mut self) {
        // No outstanding result is ever awaited by the worker: capacity one
        // and the flight's exclusive borrow bound it to one result.
        let _ = self.close();
    }
}

pub(super) struct Flight<'a> {
    owner: &'a mut HostPrefetch,
    pending: bool,
}

impl Flight<'_> {
    pub(super) fn wait(mut self) -> Result<PendingWindow> {
        let result = self.owner.results.recv();
        self.pending = false;
        result.map_err(|_| Error::State("resident prefetch result lost".into()))?
    }
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        if self.pending {
            let _ = self.owner.close();
        }
    }
}
