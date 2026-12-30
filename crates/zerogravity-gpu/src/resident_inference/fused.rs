//! Native multi-row lowering, with original per-session logical/physical owners.
use super::*;

#[cfg(all(feature = "hip-source", target_os = "linux"))]
mod packed;

// Both lowerings retain the same physical flight and all-row publisher.
enum CohortProgram<'a> {
    Batch(&'a mut BatchProgram, Vec<Vec<StateBinding>>),
    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    Packed(&'a mut ResidentProgram, &'a packed::Rows),
}

impl CohortProgram<'_> {
    fn sampler(&self) -> Result<&[Handle; 3]> {
        match self {
            Self::Batch(program, _) => Ok(program.greedy_workspace()),
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            Self::Packed(_, rows) => rows.sampler(),
        }
    }
}

pub(super) enum FusedExecution {
    Native,
    #[cfg(all(
        feature = "cuda",
        any(feature = "qualification", feature = "cuda-native")
    ))]
    #[cfg_attr(
        not(feature = "qualification"),
        allow(
            dead_code,
            reason = "production selector is compiled before ordinary serving is permitted to use it"
        )
    )]
    Production,
    #[cfg(all(
        feature = "cuda",
        any(feature = "qualification", feature = "cuda-native")
    ))]
    CaptureWarm,
    #[cfg(all(
        feature = "cuda",
        any(feature = "qualification", feature = "cuda-native")
    ))]
    #[cfg_attr(
        not(feature = "qualification"),
        allow(
            dead_code,
            reason = "production graph owner is compiled but no serving path selects it yet"
        )
    )]
    Graph(Arc<super::graph::CapturedResidentGraph>),
}

struct FusedRequest<'a> {
    device_tokens: Option<&'a [&'a ResidentToken]>,
    readout: Readout,
    execution: FusedExecution,
    prior: Option<&'a [Vec<Domain>]>,
    position_offset: usize,
    advance_count: u64,
}

#[cfg(all(
    feature = "cuda",
    any(feature = "qualification", feature = "cuda-native")
))]
fn graph_readout(
    rows: usize,
    output: ResidentOutput,
    readout: Readout,
    device_tokens: bool,
) -> Result<()> {
    if !matches!(rows, 2 | 4 | 8)
        || device_tokens
        || !matches!(
            (output, readout),
            (ResidentOutput::StateOnly, Readout::None)
                | (ResidentOutput::Logits, Readout::Logits | Readout::Greedy)
        )
    {
        return Err(Error::Unsupported(
            "graph requires native host-token band and matching typed body/readout".into(),
        ));
    }
    Ok(())
}

impl ResidentModel {
    /// Only an admitted HIP tile can lower independent packed rows. The
    /// CUDA word tile uses different projections and state transports.
    pub fn supports_packed_cohort(&self) -> bool {
        #[cfg(all(feature = "hip-source", target_os = "linux"))]
        {
            !self.native_batch
                && self.prompt.is_some_and(|widths| widths.maximum >= 8)
                && crate::backend::is_gfx1151(self.service.client())
        }
        #[cfg(not(all(feature = "hip-source", target_os = "linux")))]
        false
    }

    /// Full-vocabulary control on CUDA or packed HIP. Only the existing
    /// cohort commit may publish the independent roots.
    pub async fn prepare_logits_fused_cohort(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, u32)],
    ) -> Result<PreparedResidentCohort> {
        self.prepare_fused_mode(rows, None, Readout::Logits).await
    }

    /// Advance one original teacher token per row without producing logits or
    /// generated-token packets. The original state-producing plan prefix and
    /// checked all-row publisher retain every independent session owner.
    pub async fn prepare_state_fused_cohort(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, u32)],
    ) -> Result<PreparedResidentCohort> {
        self.prepare_fused_mode(rows, None, Readout::None).await
    }

    /// None is a checked capacity refusal before any GPU submission.
    pub async fn prepare_state_fused_cohort_admitted(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, u32)],
    ) -> Result<Option<PreparedResidentCohort>> {
        self.prepare_fused_mode_admitted(rows, None, Readout::None)
            .await
    }

    /// Advance an equal-length multi-token prompt chunk per row while keeping
    /// every original session root unpublished until the final all-row Ready.
    /// Intermediate native candidates are private and may be discarded as one
    /// logical rollback if any later step refuses or fails.
    pub async fn prepare_state_temporal_fused_cohort_admitted(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, &[u32])],
    ) -> Result<Option<PreparedResidentCohort>> {
        self.prepare_temporal_fused_cohort_admitted(rows, Readout::None)
            .await
    }

    /// One native full-model batch and source-exact device greedy selection.
    /// Each independent output packet gains its producer only at cohort commit.
    pub async fn prepare_greedy_fused_cohort(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, u32)],
    ) -> Result<PreparedResidentCohort> {
        self.prepare_fused_mode(rows, None, Readout::Greedy).await
    }

    /// Multi-token prompt chunk with one terminal native greedy readout. Every
    /// intermediate token is state-only and no original root publishes before
    /// the terminal cohort has completed.
    pub async fn prepare_greedy_temporal_fused_cohort_admitted(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, &[u32])],
    ) -> Result<Option<PreparedResidentCohort>> {
        self.prepare_temporal_fused_cohort_admitted(rows, Readout::Greedy)
            .await
    }

    /// None means only a checked capacity refusal before any GPU submission.
    /// Errors, including unknown completion, must never select a smaller retry.
    pub async fn prepare_greedy_fused_cohort_admitted(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, u32)],
    ) -> Result<Option<PreparedResidentCohort>> {
        self.prepare_fused_mode_admitted(rows, None, Readout::Greedy)
            .await
    }

    async fn prepare_temporal_fused_cohort_admitted(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, &[u32])],
        readout: Readout,
    ) -> Result<Option<PreparedResidentCohort>> {
        let steps = rows
            .first()
            .map(|(_, tokens)| tokens.len())
            .ok_or_else(|| Error::State("empty temporal resident cohort".into()))?;
        if !matches!(rows.len(), 2 | 4 | 8)
            || !(2..=32).contains(&steps)
            || rows.iter().any(|(_, tokens)| tokens.len() != steps)
        {
            return Err(Error::Unsupported(
                "temporal resident cohort requires 2/4/8-row equal chunks of 2..32 tokens".into(),
            ));
        }

        let advance_count =
            u64::try_from(steps).map_err(|_| Error::Limit("temporal token count".into()))?;
        let mut prior: Option<Vec<Vec<Domain>>> = None;
        let mut total_dispatches = 0usize;
        let mut total_fused_dispatches = 0usize;
        let mut prior_chunk_bytes = vec![0usize; rows.len()];
        let mut prior_state_only_steps = vec![0usize; rows.len()];
        let mut prior_logit_steps = vec![0usize; rows.len()];

        for step in 0..steps {
            let inputs = rows
                .iter()
                .map(|(session, tokens)| (*session, tokens[step]))
                .collect::<Vec<_>>();
            let final_step = step + 1 == steps;
            let step_readout = if final_step { readout } else { Readout::None };
            let prepared = self
                .prepare_fused_execution_from(
                    &inputs,
                    FusedRequest {
                        device_tokens: None,
                        readout: step_readout,
                        execution: FusedExecution::Native,
                        prior: prior.as_deref(),
                        position_offset: step,
                        advance_count: if final_step { advance_count } else { 1 },
                    },
                )
                .await?;
            let Some(mut cohort) = prepared else {
                return Ok(None);
            };
            total_dispatches = total_dispatches
                .checked_add(cohort.dispatches)
                .ok_or_else(|| Error::Limit("temporal dispatch count overflow".into()))?;
            total_fused_dispatches = total_fused_dispatches
                .checked_add(cohort.fused_dispatches)
                .ok_or_else(|| Error::Limit("temporal fused dispatch overflow".into()))?;

            if final_step {
                cohort.dispatches = total_dispatches;
                cohort.fused_dispatches = total_fused_dispatches;
                for (row, prepared) in cohort.prepared.iter_mut().enumerate() {
                    prepared.readback.dispatches = usize::from(row == 0) * total_dispatches;
                    prepared.readback.chunk_bytes = prepared
                        .readback
                        .chunk_bytes
                        .checked_add(prior_chunk_bytes[row])
                        .ok_or_else(|| Error::Limit("temporal readback bytes overflow".into()))?;
                    prepared.readback.state_only_steps = prepared
                        .readback
                        .state_only_steps
                        .checked_add(prior_state_only_steps[row])
                        .ok_or_else(|| Error::Limit("temporal state step overflow".into()))?;
                    prepared.readback.logit_steps = prepared
                        .readback
                        .logit_steps
                        .checked_add(prior_logit_steps[row])
                        .ok_or_else(|| Error::Limit("temporal logit step overflow".into()))?;
                }
                return Ok(Some(cohort));
            }

            if cohort.native_greedy_dispatches != 0 {
                return Err(Error::State(
                    "intermediate temporal cohort produced greedy work".into(),
                ));
            }
            let PreparedResidentCohort { prepared, .. } = cohort;
            let mut next_prior = Vec::with_capacity(rows.len());
            for (row, prepared) in prepared.into_iter().enumerate() {
                let PreparedInference {
                    attempt: _,
                    domains,
                    derived,
                    ready,
                    readback,
                } = prepared;
                if !derived.is_empty()
                    || readback.state_only_steps != 1
                    || readback.logit_steps != 0
                    || !readback.logits.is_empty()
                    || readback.device_token.is_some()
                {
                    return Err(Error::State(
                        "intermediate temporal cohort readout changed".into(),
                    ));
                }
                prior_chunk_bytes[row] =
                    prior_chunk_bytes[row]
                        .checked_add(readback.chunk_bytes)
                        .ok_or_else(|| Error::Limit("temporal readback bytes overflow".into()))?;
                prior_state_only_steps[row] = prior_state_only_steps[row]
                    .checked_add(readback.state_only_steps)
                    .ok_or_else(|| Error::Limit("temporal state step overflow".into()))?;
                prior_logit_steps[row] =
                    prior_logit_steps[row]
                        .checked_add(readback.logit_steps)
                        .ok_or_else(|| Error::Limit("temporal logit step overflow".into()))?;
                drop(ready);
                next_prior.push(domains);
            }
            prior = Some(next_prior);
        }
        Err(Error::State(
            "temporal resident cohort produced no terminal Ready".into(),
        ))
    }

    /// Read original packet words on the GPU under their exact producing roots.
    /// Public host ID/max metadata never selects the next source embedding row.
    pub async fn prepare_device_tokens_fused_cohort(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, &ResidentToken)],
    ) -> Result<PreparedResidentCohort> {
        let sessions = rows
            .iter()
            .map(|(session, _)| (*session, 0))
            .collect::<Vec<_>>();
        let tokens = rows.iter().map(|(_, token)| *token).collect::<Vec<_>>();
        self.prepare_fused_mode(&sessions, Some(&tokens), Readout::Greedy)
            .await
    }

    /// Device packets retain their original producer and physical lease checks.
    pub async fn prepare_device_tokens_fused_cohort_admitted(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, &ResidentToken)],
    ) -> Result<Option<PreparedResidentCohort>> {
        let sessions = rows
            .iter()
            .map(|(session, _)| (*session, 0))
            .collect::<Vec<_>>();
        let tokens = rows.iter().map(|(_, token)| *token).collect::<Vec<_>>();
        self.prepare_fused_mode_admitted(&sessions, Some(&tokens), Readout::Greedy)
            .await
    }

    async fn prepare_fused_mode(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, u32)],
        device_tokens: Option<&[&ResidentToken]>,
        readout: Readout,
    ) -> Result<PreparedResidentCohort> {
        self.prepare_fused_mode_admitted(rows, device_tokens, readout)
            .await?
            .ok_or_else(|| Error::Limit("native resident batch admission exhausted".into()))
    }

    async fn prepare_fused_mode_admitted(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, u32)],
        device_tokens: Option<&[&ResidentToken]>,
        readout: Readout,
    ) -> Result<Option<PreparedResidentCohort>> {
        self.prepare_fused_execution(rows, device_tokens, readout, FusedExecution::Native)
            .await
    }

    pub(super) async fn prepare_fused_execution(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, u32)],
        device_tokens: Option<&[&ResidentToken]>,
        readout: Readout,
        execution: FusedExecution,
    ) -> Result<Option<PreparedResidentCohort>> {
        self.prepare_fused_execution_from(
            rows,
            FusedRequest {
                device_tokens,
                readout,
                execution,
                prior: None,
                position_offset: 0,
                advance_count: 1,
            },
        )
        .await
    }

    async fn prepare_fused_execution_from(
        self: &Arc<Self>,
        rows: &[(&ResidentSession, u32)],
        request: FusedRequest<'_>,
    ) -> Result<Option<PreparedResidentCohort>> {
        let FusedRequest {
            device_tokens,
            readout,
            execution,
            prior,
            position_offset,
            advance_count,
        } = request;
        if advance_count == 0
            || prior.is_some()
                && (!matches!(execution, FusedExecution::Native) || device_tokens.is_some())
        {
            return Err(Error::State(
                "temporal fused execution requires native host-token ownership".into(),
            ));
        }
        #[cfg(all(
            feature = "cuda",
            any(feature = "qualification", feature = "cuda-native")
        ))]
        let mut execution = execution;
        #[cfg(all(
            feature = "cuda",
            any(feature = "qualification", feature = "cuda-native")
        ))]
        if let FusedExecution::Graph(graph) = &execution {
            // Refuse mismatched body/readout or device feedback before roots,
            // attempts, candidates, packet/workspace admission or queue work.
            graph_readout(rows.len(), graph.output(), readout, device_tokens.is_some())?;
        }
        let output = if matches!(readout, Readout::None) {
            ResidentOutput::StateOnly
        } else {
            ResidentOutput::Logits
        };
        let packed_decode = self.supports_packed_cohort()
            && matches!(execution, FusedExecution::Native)
            && output == ResidentOutput::Logits
            && prior.is_none()
            && position_offset == 0
            && advance_count == 1;
        if !self.native_batch && !packed_decode {
            return Err(Error::Unsupported(
                "resident cohort needs CUDA or a packed HIP single-step readout".into(),
            ));
        }
        let bases = rows.iter().map(|(s, _)| s.binding()).collect::<Vec<_>>();
        let roots = ResidentBatchRows::new(&bases, 1)?;
        let priors = match prior {
            Some(prior) if prior.len() == rows.len() => prior.iter().map(Vec::as_slice).collect(),
            Some(_) => {
                return Err(Error::State(
                    "temporal fused prior row coverage differs".into(),
                ));
            }
            None => rows
                .iter()
                .map(|(session, _)| session.domains.as_slice())
                .collect::<Vec<_>>(),
        };
        if !matches!(rows.len(), 2 | 4 | 8) {
            return Err(Error::Unsupported(
                "resident native batch rows must be 2/4/8".into(),
            ));
        }
        if roots.source() != self.service.source_identity() {
            return Err(Error::State("native resident batch source mismatch".into()));
        }
        self.service.ensure_usable()?;
        if let Some(tokens) = device_tokens {
            if tokens.len() != rows.len() {
                return Err(Error::State("native batch packet coverage".into()));
            }
            for ((session, _), token) in rows.iter().zip(tokens) {
                if token.producer != Some(session.binding())
                    || !Arc::ptr_eq(token.lease.service(), &self.service)
                    || token.lease.source_identity() != self.service.source_identity()
                    || token.lease.service_generation() != self.service.generation()
                    || !token.lease.is_initialized()
                    || token.lease.bytes() != 12
                {
                    return Err(Error::State(
                        "stale/foreign native batch device token".into(),
                    ));
                }
            }
        }
        let positions = roots
            .frontiers()
            .map(|frontier| {
                usize::try_from(frontier)
                    .map_err(|_| Error::Limit("native resident batch frontier overflow".into()))?
                    .checked_add(position_offset)
                    .ok_or_else(|| Error::Limit("native resident batch position overflow".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        if positions.iter().any(|&position| position >= self.capacity)
            || bases.iter().any(|base| {
                base.frontier()
                    .checked_add(advance_count)
                    .is_none_or(|frontier| frontier > self.capacity as u64)
            })
        {
            return Err(Error::Limit(
                "native resident batch capacity exhausted".into(),
            ));
        }
        #[cfg(all(
            feature = "cuda",
            any(feature = "qualification", feature = "cuda-native")
        ))]
        if let FusedExecution::Graph(graph) = &execution {
            graph.validate(self, rows.len(), &positions, readout)?;
        }
        let mut attempts = Vec::with_capacity(rows.len());
        for (index, (session, token)) in rows.iter().enumerate() {
            if !Arc::ptr_eq(&session.model, self) || u64::from(*token) >= self.vocab {
                return Err(Error::State(
                    "foreign/invalid native resident batch row".into(),
                ));
            }
            self.validate_domains(priors[index], true)?;
            attempts.push(session.authority.begin_advance(advance_count)?);
        }
        let staging_bytes = self
            .state_bytes
            .checked_mul(rows.len())
            .ok_or_else(|| Error::Limit("native resident batch admission overflow".into()))?;
        let packet_bytes = if matches!(readout, Readout::Greedy) {
            rows.len() * 12
        } else {
            0
        };
        #[cfg(all(feature = "hip-source", target_os = "linux"))]
        let packed = packed_decode
            .then(|| packed::Layout::new(self.vocab as usize, rows.len(), readout))
            .transpose()?;
        let allocation = self.allocation.lock().await;
        // This lock follows any prior actual terminal completion. Account the
        // complete candidate/packet/workspace footprint before retiring an idle
        // band or allocating a single candidate. No scheduler byte credits.
        #[cfg(all(
            feature = "cuda",
            any(feature = "qualification", feature = "cuda-native")
        ))]
        let mut graph_to_retire = None;
        {
            let mut workspace = self.workspace.lock().await;
            self.service.ensure_usable()?;
            let same_band = workspace
                .batch
                .as_ref()
                .is_some_and(|b| b.rows == rows.len());
            #[cfg(all(
                feature = "cuda",
                any(feature = "qualification", feature = "cuda-native")
            ))]
            if let Some(batch) = workspace.batch.as_ref() {
                if batch.graph_cache.is_capturing()
                    && !matches!(execution, FusedExecution::CaptureWarm)
                {
                    return Err(Error::State(
                        "production graph capture owns the native batch workspace".into(),
                    ));
                }
                if matches!(execution, FusedExecution::CaptureWarm)
                    && !batch.graph_cache.is_capturing()
                {
                    return Err(Error::State(
                        "graph capture warm requires the live capture owner".into(),
                    ));
                }
            }
            #[cfg(all(
                feature = "cuda",
                any(feature = "qualification", feature = "cuda-native")
            ))]
            if matches!(execution, FusedExecution::Production) {
                execution = if device_tokens.is_some() || !same_band {
                    FusedExecution::Native
                } else {
                    let batch = workspace
                        .batch
                        .as_ref()
                        .expect("same native batch band checked above");
                    let parameters = rows
                        .iter()
                        .zip(&positions)
                        .map(|((_, token), &position)| RuntimeParameters {
                            token: *token,
                            position,
                            valid_tokens: position + 1,
                        })
                        .collect::<Vec<_>>();
                    match batch
                        .graph_cache
                        .compatible(self, &batch.program, &parameters, output)?
                    {
                        Some(graph) => {
                            graph_readout(
                                rows.len(),
                                graph.output(),
                                readout,
                                device_tokens.is_some(),
                            )?;
                            graph.validate(self, rows.len(), &positions, readout)?;
                            FusedExecution::Graph(graph)
                        }
                        None => FusedExecution::Native,
                    }
                };
            }
            #[cfg(all(
                feature = "cuda",
                any(feature = "qualification", feature = "cuda-native")
            ))]
            if !same_band && let Some(batch) = workspace.batch.as_ref() {
                if batch.graph_cache.is_capturing() {
                    return Err(Error::State(
                        "production graph capture blocks batch replacement".into(),
                    ));
                }
                if batch.program.graph_pinned() && !batch.graph_cache.is_live() {
                    return Err(Error::State(
                        "externally owned graph must retire before band replacement".into(),
                    ));
                }
                if batch.graph_cache.is_live() && !batch.program.graph_pinned() {
                    return Err(Error::State(
                        "production graph cache lost its batch workspace pin".into(),
                    ));
                }
            }
            #[cfg(all(
                feature = "cuda",
                any(feature = "qualification", feature = "cuda-native")
            ))]
            if let FusedExecution::Graph(graph) = &execution {
                let batch = workspace
                    .batch
                    .as_ref()
                    .ok_or_else(|| Error::State("graph workspace absent".into()))?;
                // Graph-only cold metadata. Native retains its accepted
                // parameter construction after private candidate binding.
                let parameters = rows
                    .iter()
                    .zip(&positions)
                    .map(|((_, token), &position)| RuntimeParameters {
                        token: *token,
                        position,
                        valid_tokens: position + 1,
                    })
                    .collect::<Vec<_>>();
                graph.validate_program(&batch.program, &parameters)?;
            }
            let reclaimable = if same_band {
                0
            } else {
                workspace
                    .batch
                    .as_ref()
                    .map(|b| b.program.budget().owned_bytes())
                    .transpose()?
                    .unwrap_or(0)
            };
            #[cfg(all(
                feature = "cuda",
                any(feature = "qualification", feature = "cuda-native")
            ))]
            let reclaimable = if same_band {
                reclaimable
            } else {
                reclaimable
                    .checked_add(
                        workspace
                            .batch
                            .as_ref()
                            .map(|batch| batch.graph_cache.reclaimable_bytes())
                            .unwrap_or(0),
                    )
                    .ok_or_else(|| Error::Limit("native graph reclaimable bytes overflow".into()))?
            };
            let workspace_bytes = if !self.native_batch {
                #[cfg(all(feature = "hip-source", target_os = "linux"))]
                {
                    packed.as_ref().expect("packed plan").bytes()?
                }
                #[cfg(not(all(feature = "hip-source", target_os = "linux")))]
                unreachable!("packed admission checked above")
            } else if same_band {
                0
            } else {
                BatchProgram::preflight(&workspace.program, rows.len())?.owned_bytes()?
            };
            let required = staging_bytes
                .checked_add(packet_bytes)
                .and_then(|n| n.checked_add(workspace_bytes))
                .ok_or_else(|| Error::Limit("native resident batch admission overflow".into()))?;
            let available = self
                .service
                .remaining_capacity()?
                .checked_add(reclaimable)
                .ok_or_else(|| Error::Limit("native resident batch capacity overflow".into()))?;
            if required > available || staging_bytes as u64 > self.service.budget().remaining()? {
                return Ok(None);
            }
            if !same_band {
                #[cfg(all(
                    feature = "cuda",
                    any(feature = "qualification", feature = "cuda-native")
                ))]
                if let Some(batch) = workspace.batch.as_mut()
                    && batch.program.graph_pinned()
                {
                    graph_to_retire = batch.graph_cache.take_for_retirement()?;
                }
                #[cfg(all(
                    feature = "cuda",
                    any(feature = "qualification", feature = "cuda-native")
                ))]
                if graph_to_retire.is_none() {
                    workspace.batch = None;
                }
                #[cfg(not(all(
                    feature = "cuda",
                    any(feature = "qualification", feature = "cuda-native")
                )))]
                {
                    workspace.batch = None;
                }
            }
        }
        #[cfg(all(
            feature = "cuda",
            any(feature = "qualification", feature = "cuda-native")
        ))]
        if let Some((graph, root)) = graph_to_retire {
            graph.retire(root).await?;
            let mut workspace = self.workspace.lock().await;
            let batch = workspace
                .batch
                .as_ref()
                .ok_or_else(|| Error::State("retired graph batch workspace disappeared".into()))?;
            if batch.rows == rows.len() || batch.program.graph_pinned() {
                return Err(Error::State(
                    "retired production graph did not release replaced batch workspace".into(),
                ));
            }
            workspace.batch = None;
        }
        let mut candidates = Vec::with_capacity(rows.len());
        for _ in rows {
            candidates.push(self.allocate_uninitialized_state()?);
        }
        let bindings = priors
            .iter()
            .zip(&candidates)
            .zip(&positions)
            .map(|((prior, candidate), &position)| bind_domains(prior, candidate, position))
            .collect::<Result<Vec<_>>>()?;
        let parameters = rows
            .iter()
            .zip(&positions)
            .map(|((_, token), &position)| RuntimeParameters {
                token: *token,
                position,
                valid_tokens: position + 1,
            })
            .collect::<Vec<_>>();
        // State initialization uses allocation -> queue. Preserve that order
        // while admitting a cold batch workspace, before selecting a slot.
        let packets = if matches!(readout, Readout::Greedy) {
            (0..rows.len())
                .map(|_| self.service.allocate_uninitialized(12, BufferRole::Output))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let ticket = self.service.queue().submit(
            self.service.budget(),
            self.service.owner().clone(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: staging_bytes as u64,
            }],
            None,
        )?;
        let mut slot = ticket.wait().await?;
        let mut workspace = self.workspace.lock().await;
        if workspace
            .batch
            .as_ref()
            .is_some_and(|b| b.rows != rows.len())
        {
            #[cfg(all(
                feature = "cuda",
                any(feature = "qualification", feature = "cuda-native")
            ))]
            if workspace
                .batch
                .as_ref()
                .is_some_and(|b| b.program.graph_pinned())
            {
                return Err(Error::State("graph workspace cannot be reclaimed".into()));
            }
            // The shared workspace lock follows the actual terminal event.
            // A different row band may retire the previous idle workspace.
            workspace.batch = None;
        }
        if self.native_batch && workspace.batch.is_none() {
            let batch_budget = BatchProgram::preflight(&workspace.program, rows.len())?;
            let required = batch_budget.owned_bytes()?;
            let available = self.service.remaining_capacity()?;
            if required > available {
                return Err(Error::resource(
                    "GPU provider memory / VRAM budget",
                    "native resident batch workspace admission",
                    required as u64,
                    available as u64,
                ));
            }
            slot.begin_submission()?;
            let mut initialization = self.service.begin_initialization(bases[0].root())?;
            let mut leases = Vec::new();
            let program = BatchProgram::prepare(
                self.service.client(),
                &workspace.program,
                rows.len(),
                |role, count, data| {
                    let role = match role {
                        ResidentBufferRole::Source => BufferRole::ImmutableWeights,
                        ResidentBufferRole::Value | ResidentBufferRole::Parameter => {
                            BufferRole::Activation
                        }
                        ResidentBufferRole::Workspace | ResidentBufferRole::Status => {
                            BufferRole::Scratch
                        }
                    };
                    let lease = match data {
                        AllocationInit::Empty => initialization.allocate_empty(count, role)?,
                        AllocationInit::Upload(data) => {
                            if data.len() != count {
                                return Err(Error::State("native batch initializer length".into()));
                            }
                            initialization.upload_bytes(data, role)?
                        }
                    };
                    let handle = lease.handle();
                    leases.push((lease, DeviceAccess::Write));
                    Ok(handle)
                },
            )?;
            if program.rows() != rows.len()
                || program.budget().owned_bytes()? != batch_budget.owned_bytes()?
            {
                return Err(Error::State(
                    "native batch prepared geometry/budget changed".into(),
                ));
            }
            for handle in program.owned_handles() {
                lease_for(&leases, &handle)?;
            }
            if leases.iter().map(|(l, _)| l.bytes()).sum::<usize>() != batch_budget.owned_bytes()? {
                return Err(Error::State("native batch allocation coverage".into()));
            }
            let ready = initialization.complete_sync().await?;
            if ready.outputs().len() != leases.len() {
                return Err(Error::State(
                    "native batch initialization incomplete".into(),
                ));
            }
            workspace.batch = Some(BatchWorkspace {
                program,
                leases,
                rows: rows.len(),
                #[cfg(all(
                    feature = "cuda",
                    any(feature = "qualification", feature = "cuda-native")
                ))]
                graph_cache: super::graph::ProductionGraphCache::cold(),
            });
            // Initialization reached a real terminal sync. Retire its slot,
            // then release the workspace before waiting for execution: a singleton
            // worker selected meanwhile may need that same workspace lock.
            slot.finish()?;
            drop(workspace);
            let ticket = self.service.queue().submit(
                self.service.budget(),
                self.service.owner().clone(),
                &[AllocationRequest {
                    kind: AllocationClass::Scratch,
                    bytes: staging_bytes as u64,
                }],
                None,
            )?;
            slot = ticket.wait().await?;
            workspace = self.workspace.lock().await;
        }
        let device_buffers = device_tokens.map(|tokens| {
            tokens
                .iter()
                .map(|token| DeviceBuffer::new(token.lease.handle(), 3))
                .collect::<Vec<_>>()
        });
        let packet_handles = packets
            .iter()
            .map(ResidentLease::handle)
            .collect::<Vec<_>>();
        let workspace = &mut *workspace;
        let expected_count = workspace.program.plan().proposed_domains().len();
        #[cfg(all(feature = "hip-source", target_os = "linux"))]
        let packed_rows;
        let (mut program, mut accesses) = if let Some(batch) = workspace.batch.as_mut() {
            batch
                .program
                .validate_runtime(self.service.client(), &parameters, &bindings)?;
            if let Some(tokens) = &device_buffers {
                batch.program.validate_device_tokens(
                    self.service.client(),
                    &parameters,
                    &bindings,
                    tokens,
                )?;
            }
            if matches!(readout, Readout::Greedy) {
                let logits = batch
                    .program
                    .logits()
                    .ok_or_else(|| Error::State("native batch missing logit geometry".into()))?;
                crate::resident_batch_greedy::validate(
                    self.service.client(),
                    &logits.handle,
                    self.vocab as usize,
                    rows.len(),
                    batch.program.greedy_workspace(),
                    &packet_handles,
                    &batch.program.status(),
                )?;
            }
            let handles = batch.program.execution_handles(output);
            let accesses = workspace
                .leases
                .iter()
                .chain(&batch.leases)
                .filter(|(l, _)| handles.iter().any(|h| same_handle(h, &l.handle())))
                .cloned()
                .collect::<Vec<_>>();
            for handle in handles {
                lease_for(&accesses, &handle)?;
            }
            (CohortProgram::Batch(&mut batch.program, bindings), accesses)
        } else {
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            {
                let mut accesses = workspace.logit_accesses.clone();
                packed_rows = packed.expect("packed plan").bind(
                    &self.service,
                    &workspace.program,
                    &parameters,
                    bindings,
                    device_buffers.as_deref(),
                    &packet_handles,
                    &mut accesses,
                )?;
                (
                    CohortProgram::Packed(&mut workspace.program, &packed_rows),
                    accesses,
                )
            }
            #[cfg(not(all(feature = "hip-source", target_os = "linux")))]
            unreachable!("batch workspace prepared above")
        };
        if let Some(tokens) = device_tokens {
            accesses.extend(
                tokens
                    .iter()
                    .map(|token| (token.lease.clone(), DeviceAccess::Read)),
            );
        }
        accesses.extend(
            packets
                .iter()
                .cloned()
                .map(|lease| (lease, DeviceAccess::Write)),
        );
        // Forked sessions can retain the same complete, immutable prefix.
        // Pin each validated prior once; never merge private writes.
        let reads = priors
            .iter()
            .flat_map(|domains| domains.iter())
            .flat_map(|domain| &domain.leases)
            .cloned()
            .map(|lease| (lease, DeviceAccess::Read))
            .collect();
        accesses.extend(dedupe_resident_accesses(reads)?);
        for candidate in &candidates {
            self.validate_domains(candidate, false)?;
            accesses.extend(
                candidate
                    .iter()
                    .flat_map(|d| d.leases.iter())
                    .cloned()
                    .map(|l| (l, DeviceAccess::Write)),
            );
        }
        drop(allocation);
        slot.begin_submission()?;
        let flight = self.service.submit_cohort(&bases, &accesses)?;
        #[cfg(all(
            feature = "cuda",
            any(feature = "qualification", feature = "cuda-native")
        ))]
        let mut flight = flight;
        let launch_native = |program: &mut BatchProgram, bindings: &[Vec<StateBinding>]| {
            if let Some(tokens) = &device_buffers {
                program.launch_device_tokens(
                    self.service.client(),
                    &parameters,
                    bindings,
                    tokens,
                    output,
                )
            } else {
                program.launch(self.service.client(), &parameters, bindings, output)
            }
        };
        use zerogravity_core::provider::ExecutionMode;
        let (mut submitted, execution_mode) = match (&mut program, &execution) {
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            (CohortProgram::Packed(program, packed), _) => (
                program.launch_packed_cohort(
                    self.service.client(),
                    &packed.positions,
                    device_buffers.as_deref(),
                    &packed.logits,
                )?,
                ExecutionMode::Native,
            ),
            (CohortProgram::Batch(program, bindings), FusedExecution::Native) => {
                (launch_native(program, bindings)?, ExecutionMode::Native)
            }
            #[cfg(all(
                feature = "cuda",
                any(feature = "qualification", feature = "cuda-native")
            ))]
            (CohortProgram::Batch(..), FusedExecution::Production) => {
                return Err(Error::State(
                    "production graph selector remained unresolved before submission".into(),
                ));
            }
            #[cfg(all(
                feature = "cuda",
                any(feature = "qualification", feature = "cuda-native")
            ))]
            (CohortProgram::Batch(program, bindings), FusedExecution::CaptureWarm) => {
                (launch_native(program, bindings)?, ExecutionMode::Native)
            }
            #[cfg(all(
                feature = "cuda",
                any(feature = "qualification", feature = "cuda-native")
            ))]
            (CohortProgram::Batch(program, bindings), FusedExecution::Graph(graph)) => (
                graph.launch(&mut flight, program, &parameters, bindings)?,
                ExecutionMode::Graph,
            ),
        };
        if submitted.proposals.len() != expected_count * rows.len()
            || submitted.fused_dispatches == 0
        {
            return Err(Error::State(
                "incomplete native batch effect/dispatch receipt".into(),
            ));
        }
        let mut native_greedy_dispatches = 0;
        if matches!(readout, Readout::Greedy) {
            let logits = submitted
                .logits
                .as_ref()
                .ok_or_else(|| Error::State("native greedy missing logits".into()))?;
            let receipt = crate::resident_batch_greedy::launch(
                self.service.client(),
                &logits.handle,
                self.vocab as usize,
                rows.len(),
                program.sampler()?,
                &packet_handles,
                &submitted.status,
            )?;
            submitted.dispatches += receipt.dispatches;
            native_greedy_dispatches = receipt.native_dispatches;
        }
        #[cfg(feature = "hardware-abort-probe")]
        if self
            .abort_after_launch
            .fetch_update(
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
                |remaining| remaining.checked_sub(1),
            )
            .is_ok_and(|remaining| remaining == 1)
        {
            self.launch_seen
                .store(flight.handles().len(), std::sync::atomic::Ordering::Release);
            std::future::pending::<()>().await;
        }
        let expected = workspace.program.plan().proposed_domains();
        for ((actual, wanted), domains) in submitted
            .proposals
            .chunks_exact(expected.len())
            .map(|chunk| (chunk, expected))
            .zip(&candidates)
        {
            for ((version, buffers), expected) in actual.iter().zip(wanted) {
                let domain = domains
                    .iter()
                    .find(|d| d.slot == version.slot)
                    .ok_or_else(|| Error::State("native batch foreign domain receipt".into()))?;
                let a = buffers.handles();
                let b = domain.buffers.handles();
                if version != expected
                    || a.len() != b.len()
                    || a.iter().zip(&b).any(|(a, b)| !same_handle(a, b))
                {
                    return Err(Error::State("native batch state receipt mismatch".into()));
                }
            }
        }
        let expected_logits = (self.vocab as usize)
            .checked_mul(rows.len())
            .ok_or_else(|| Error::Limit("native batch logit size".into()))?;
        match (&submitted.logits, output) {
            (None, ResidentOutput::StateOnly) => {}
            (Some(logits), ResidentOutput::Logits) if logits.elements == expected_logits => {}
            _ => return Err(Error::State("native batch readout geometry".into())),
        }
        let mut reads = vec![lease_for(&accesses, &submitted.status)?.readback(0, 4)?];
        match readout {
            Readout::Greedy => reads.extend(
                packets
                    .iter()
                    .map(|packet| packet.readback(0, 12))
                    .collect::<Result<Vec<_>>>()?,
            ),
            Readout::Logits => reads.push(
                lease_for(&accesses, &submitted.logits.as_ref().unwrap().handle)?
                    .readback(0, expected_logits * 4)?,
            ),
            Readout::None => {}
        }
        let outputs = bases
            .iter()
            .copied()
            .zip(&candidates)
            .enumerate()
            .map(|(row, (base, domains))| {
                let mut outputs = domains
                    .iter()
                    .flat_map(|d| d.leases.iter())
                    .cloned()
                    .collect::<Vec<_>>();
                outputs.extend(packets.get(row).cloned());
                (base, outputs)
            })
            .collect::<Vec<_>>();
        let (ready, read) = flight
            .complete_cohort_with_readback(&outputs, &reads, |data| {
                if !all_zero(&data[0]) {
                    return Err(Error::State("native GPU batch status refused".into()));
                }
                if matches!(readout, Readout::Greedy) {
                    for packet in &data[1..] {
                        let id = u32::from_ne_bytes(packet[0..4].try_into().unwrap());
                        let bits = u32::from_ne_bytes(packet[4..8].try_into().unwrap());
                        let flags = u32::from_ne_bytes(packet[8..12].try_into().unwrap());
                        if u64::from(id) >= self.vocab
                            || flags != 0
                            || !f32::from_bits(bits).is_finite()
                        {
                            return Err(Error::State("invalid native greedy packet".into()));
                        }
                    }
                } else if matches!(readout, Readout::Logits)
                    && words(&data[1])?.iter().any(|value| !value.is_finite())
                {
                    return Err(Error::State("nonfinite native GPU batch logits".into()));
                }
                Ok(())
            })
            .await?;
        slot.finish()?;
        let logits = if matches!(readout, Readout::Logits) {
            words(&read[1])?
        } else {
            Vec::new()
        };
        let row_bytes = match readout {
            Readout::None => 0,
            Readout::Logits => self.vocab as usize * 4,
            Readout::Greedy => 12,
        };
        let mut prepared = Vec::with_capacity(rows.len());
        let mut packets = packets.into_iter();
        for (row, ((attempt, domains), ready)) in
            attempts.into_iter().zip(candidates).zip(ready).enumerate()
        {
            prepared.push(PreparedInference {
                attempt,
                domains,
                derived: Vec::new(),
                ready,
                readback: InferenceReadback {
                    // Shared physical work is counted once across the cohort.
                    dispatches: if row == 0 { submitted.dispatches } else { 0 },
                    logits: if matches!(readout, Readout::Logits) {
                        logits[row * self.vocab as usize..(row + 1) * self.vocab as usize].to_vec()
                    } else {
                        Vec::new()
                    },
                    state_only_steps: usize::from(output == ResidentOutput::StateOnly),
                    logit_steps: usize::from(output == ResidentOutput::Logits),
                    bytes: row_bytes + usize::from(row == 0) * 4,
                    chunk_bytes: row_bytes + usize::from(row == 0) * 4,
                    device_token: packets.next().map(|lease| ResidentToken {
                        lease,
                        producer: None,
                        id: u32::from_ne_bytes(read[row + 1][0..4].try_into().unwrap()),
                        max_bits: u32::from_ne_bytes(read[row + 1][4..8].try_into().unwrap()),
                    }),
                    ..Default::default()
                },
            });
        }
        Ok(Some(PreparedResidentCohort {
            model: Arc::clone(self),
            roots,
            prepared,
            dispatches: submitted.dispatches,
            fused_dispatches: submitted.fused_dispatches,
            native_greedy_dispatches,
            execution_mode,
        }))
    }
}

#[cfg(all(test, feature = "qualification", feature = "cuda"))]
mod graph_readout_tests {
    use super::*;

    #[test]
    fn native_host_bands_require_matching_typed_readout() {
        for rows in [2, 4, 8] {
            graph_readout(rows, ResidentOutput::StateOnly, Readout::None, false).unwrap();
            for readout in [Readout::Logits, Readout::Greedy] {
                graph_readout(rows, ResidentOutput::Logits, readout, false).unwrap();
                assert!(graph_readout(rows, ResidentOutput::StateOnly, readout, false).is_err());
            }
            assert!(graph_readout(rows, ResidentOutput::Logits, Readout::None, false).is_err());
            for output in [ResidentOutput::StateOnly, ResidentOutput::Logits] {
                for readout in [Readout::None, Readout::Logits, Readout::Greedy] {
                    assert!(graph_readout(rows, output, readout, true).is_err());
                }
            }
        }
        for rows in [0, 1, 3, 5, 7, 16] {
            assert!(graph_readout(rows, ResidentOutput::StateOnly, Readout::None, false).is_err());
            assert!(graph_readout(rows, ResidentOutput::Logits, Readout::Logits, false).is_err());
            assert!(graph_readout(rows, ResidentOutput::Logits, Readout::Greedy, false).is_err());
        }
    }
}
