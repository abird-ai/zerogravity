//! Source-exact row region; caller retains the original resident flight.
use super::*;

/// Common launch/prepare identity. Every admitted width is a multiple of 32.
pub(super) fn row_dim(width: usize) -> CubeDim {
    CubeDim::new_1d(width.min(256) as u32)
}

pub(super) fn two_pass_dim() -> CubeDim {
    CubeDim::new_1d(32)
}

/// Both launches must admit the same scalar arena, including its range and
/// overlap, even though the one-pass row kernel never binds or writes it.
#[allow(clippy::too_many_arguments)]
fn bind_region(
    client: &Client,
    inverse: &Handle,
    input: RmsInput<'_>,
    gamma: Option<&Handle>,
    output: &Handle,
    packed: Option<&Handle>,
    status: &Handle,
    zero: &Handle,
    width: usize,
    groups: usize,
    mode: Gamma,
) -> Result<(usize, u32, BufferArg)> {
    // Keep the original physical admission envelope (including the grid limit).
    scratch_words(width, 1)?;
    let count = width
        .checked_mul(groups)
        .filter(|&n| n > 0 && u32::try_from(n).is_ok())
        .ok_or_else(|| Error::Limit("RMS region row extent".into()))?;
    let max_grid = client.properties().hardware.max_cube_count.0;
    let tail_grid = (count as u32).div_ceil(32);
    if groups > max_grid as usize || tail_grid > max_grid {
        return Err(Error::Limit("RMS region grid extent".into()));
    }
    if let Some(packed) = packed {
        validate_bindings(
            &[inverse.clone(), packed.clone()],
            &[groups, count / 2],
            input,
            gamma,
            output,
            status,
            zero,
            width,
            count,
            mode,
        )?;
    } else {
        validate_bindings(
            std::slice::from_ref(inverse),
            &[groups],
            input,
            gamma,
            output,
            status,
            zero,
            width,
            count,
            mode,
        )?;
    }
    let gamma = arg(
        gamma.unwrap_or(zero),
        if gamma.is_some() { width } else { 1 },
    );
    Ok((count, tail_grid, gamma))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch(
    client: &Client,
    inverse: &Handle,
    input: RmsInput<'_>,
    gamma: Option<&Handle>,
    output: &Handle,
    status: &Handle,
    zero: &Handle,
    width: usize,
    groups: usize,
    mode: Gamma,
) -> Result<usize> {
    let (count, _, gamma) = bind_region(
        client, inverse, input, gamma, output, None, status, zero, width, groups, mode,
    )?;
    let dim = row_dim(width);
    let grid = CubeCount::Static(groups as u32, 1, 1);
    unsafe {
        match input {
            RmsInput::Direct(input) => kernels::region_row::launch_unchecked(
                client,
                grid,
                dim,
                arg(input, count),
                arg(zero, 1),
                gamma,
                arg(output, count),
                arg(status, 1),
                width,
                mode.mode(),
            ),
            RmsInput::Residual {
                input,
                prior,
                residual,
            } => kernels::region_residual_row::launch_unchecked(
                client,
                grid,
                dim,
                arg(input, count),
                arg(prior, count),
                arg(residual, count),
                arg(zero, 1),
                gamma,
                arg(output, count),
                arg(status, 1),
                width,
                mode.mode(),
            ),
        };
    }
    Ok(1)
}

/// Native V2 row region, with the same complete owner/extent admission.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_native(
    client: &Client,
    inverse: &Handle,
    input: RmsInput<'_>,
    gamma: Option<&Handle>,
    output: &Handle,
    status: &Handle,
    zero: &Handle,
    width: usize,
    groups: usize,
    mode: Gamma,
) -> Result<usize> {
    launch_native_inner(
        client, inverse, input, gamma, output, None, status, zero, width, groups, mode,
    )
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_native_packed(
    client: &Client,
    inverse: &Handle,
    input: RmsInput<'_>,
    gamma: Option<&Handle>,
    output: &Handle,
    packed: &Handle,
    status: &Handle,
    zero: &Handle,
    width: usize,
    groups: usize,
    mode: Gamma,
) -> Result<usize> {
    launch_native_inner(
        client,
        inverse,
        input,
        gamma,
        output,
        Some(packed),
        status,
        zero,
        width,
        groups,
        mode,
    )
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
fn launch_native_inner(
    client: &Client,
    inverse: &Handle,
    input: RmsInput<'_>,
    gamma: Option<&Handle>,
    output: &Handle,
    packed: Option<&Handle>,
    status: &Handle,
    zero: &Handle,
    width: usize,
    groups: usize,
    mode: Gamma,
) -> Result<usize> {
    bind_region(
        client, inverse, input, gamma, output, packed, status, zero, width, groups, mode,
    )?;
    let (source, residual) = match input {
        RmsInput::Direct(input) => (input, None),
        RmsInput::Residual {
            input,
            prior,
            residual,
        } => (input, Some((prior, residual))),
    };
    // SAFETY: the checked region and original flight own all distinct views;
    // this caller is the admitted gfx1151 V2 route.
    unsafe {
        crate::hip::ordered_rows::OrderedRows::rms(
            client,
            width,
            groups,
            mode.mode(),
            source,
            residual,
            zero,
            gamma.unwrap_or(zero),
            output,
            packed,
            status,
        )?;
    }
    Ok(1)
}

/// Retained two-pass alternative for direct and residual input.
/// Not selected by production lowering.
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn launch_two_pass(
    client: &Client,
    inverse: &Handle,
    input: RmsInput<'_>,
    gamma: Option<&Handle>,
    output: &Handle,
    status: &Handle,
    zero: &Handle,
    width: usize,
    groups: usize,
    mode: Gamma,
) -> Result<usize> {
    let (count, tail_grid, gamma) = bind_region(
        client, inverse, input, gamma, output, None, status, zero, width, groups, mode,
    )?;
    let dim = two_pass_dim();
    unsafe {
        let grid = CubeCount::Static(groups as u32, 1, 1);
        let source = match input {
            RmsInput::Direct(source) => {
                kernels::region_inverse::launch_unchecked(
                    client,
                    grid,
                    dim,
                    arg(source, count),
                    arg(zero, 1),
                    arg(inverse, groups),
                    arg(status, 1),
                    width,
                );
                source
            }
            RmsInput::Residual {
                input,
                prior,
                residual,
            } => {
                kernels::region_residual_inverse::launch_unchecked(
                    client,
                    grid,
                    dim,
                    arg(input, count),
                    arg(prior, count),
                    arg(residual, count),
                    arg(zero, 1),
                    arg(inverse, groups),
                    arg(status, 1),
                    width,
                );
                residual
            }
        };
        kernels::normalize_weight_store::launch_unchecked(
            client,
            CubeCount::Static(tail_grid, 1, 1),
            dim,
            arg(source, count),
            arg(inverse, groups),
            gamma,
            arg(output, count),
            arg(status, 1),
            width,
            mode.mode(),
        );
    }
    Ok(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "physical HIP source-exact RMS region differential"]
    fn region_matches_staged_rms_on_hip() -> Result<()> {
        let client = cubecl::Device::Hip(Default::default()).client();
        // Include tiny/subnormal values, both signs of zero, ordinary values
        // and cancellation in the separately rounded residual.
        let pattern: [u32; 13] = [
            0, 0x80000000, 0x00010000, 0x80010000, 0x00800000, 0x1f000000, 0x9f000000, 0x3c800000,
            0xbc800000, 0x3f800000, 0xbf800000, 0x40800000, 0xc0800000,
        ];
        let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
        let zero = upload(&[0.0]);
        let read = |h: Handle| {
            client
                .read_one(h)
                .map_err(|e| Error::State(format!("RMS region readback: {e}")))
        };
        // One test exercises the whole shared region at actual source widths,
        // including more than the staged path's 64-group tile.
        for (width, groups, residual, mode, passes) in [
            (128, 8 * 47 * 16, false, Gamma::DirectF32AfterBf16, 2),
            (128, 129, false, Gamma::DirectF32AfterBf16, 1),
            (256, 65, false, Gamma::OnePlusRaw, 1),
            (1024, 1, true, Gamma::OnePlusRaw, 2),
            (2048, 17, true, Gamma::OnePlusRaw, 1),
            (5120, 2, true, Gamma::OnePlusRaw, 2),
        ] {
            let n = width * groups;
            let input: Vec<_> = (0..n)
                .map(|i| f32::from_bits(pattern[(i % width * 7 + i / width) % pattern.len()]))
                .collect();
            let prior: Vec<_> = input
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    if i % 3 == 0 {
                        -x
                    } else {
                        f32::from_bits(pattern[(i * 3 + 2) % pattern.len()])
                    }
                })
                .collect();
            let gamma: Vec<_> = (0..width)
                .map(|i| (i % 11) as f32 / 128.0 - 0.125)
                .collect();
            let gamma = upload(&gamma);
            let source = upload(&input);
            let previous = upload(&prior);
            let residual_out = client.empty(n * 4);
            let output = client.empty(n * 4);
            let inv = client.empty(groups * 4);
            let seed = if passes == 2 {
                crate::program_kernels::VIEW_OUT_OF_BOUNDS
            } else {
                0
            };
            let status = client.create_from_slice(u32::as_bytes(&[seed]));
            let binding = if residual {
                RmsInput::Residual {
                    input: &source,
                    prior: &previous,
                    residual: &residual_out,
                }
            } else {
                RmsInput::Direct(&source)
            };
            let run = |passes| {
                let submit = if passes == 2 { launch_two_pass } else { launch };
                submit(
                    &client,
                    &inv,
                    binding,
                    Some(&gamma),
                    &output,
                    &status,
                    &zero,
                    width,
                    groups,
                    mode,
                )
            };
            assert_eq!(run(passes)?, passes);
            #[cfg(target_os = "linux")]
            {
                let native_out = client.empty(n * 4);
                let native_residual = client.empty(n * 4);
                let native_status = client.create_from_slice(u32::as_bytes(&[seed]));
                let native_binding = if residual {
                    RmsInput::Residual {
                        input: &source,
                        prior: &previous,
                        residual: &native_residual,
                    }
                } else {
                    RmsInput::Direct(&source)
                };
                assert_eq!(
                    launch_native(
                        &client,
                        &inv,
                        native_binding,
                        Some(&gamma),
                        &native_out,
                        &native_status,
                        &zero,
                        width,
                        groups,
                        mode
                    )?,
                    1
                );
                assert_eq!(
                    &read(native_out)?[..],
                    &read(output.clone())?[..],
                    "native RMS width={width} groups={groups}"
                );
                if residual {
                    assert_eq!(
                        &read(native_residual.clone())?[..],
                        &read(residual_out.clone())?[..]
                    );
                }
                if mode != Gamma::DirectF32AfterBf16 {
                    let packed = client.empty(n * 2);
                    let status = client.create_from_slice(u32::as_bytes(&[seed]));
                    let result = client.empty(n * 4);
                    assert_eq!(
                        launch_native_packed(
                            &client,
                            &inv,
                            native_binding,
                            Some(&gamma),
                            &result,
                            &packed,
                            &status,
                            &zero,
                            width,
                            groups,
                            mode
                        )?,
                        1
                    );
                    let bytes = read(result)?;
                    assert_eq!(&bytes[..], &read(output.clone())?[..]);
                    let expected: Vec<_> = u32::from_bytes(&bytes)
                        .iter()
                        .map(|&w| (w >> 16) as u16)
                        .collect();
                    assert_eq!(u16::from_bytes(&read(packed)?), &expected);
                    assert_eq!(u32::from_bytes(&read(status)?), &[seed]);
                }
                assert_eq!(u32::from_bytes(&read(native_status)?), &[seed]);
            }
            let actual = read(output)?;
            assert_eq!(u32::from_bytes(&read(status)?), &[seed]);
            let actual_residual = if residual {
                Some(read(residual_out)?)
            } else {
                None
            };
            for first in (0..groups).step_by(MAX_GROUPS) {
                let rows = (groups - first).min(MAX_GROUPS);
                let lo = first * width;
                let hi = lo + rows * width;
                let staged_input = upload(&input[lo..hi]);
                let staged_prior = upload(&prior[lo..hi]);
                let staged_residual = client.empty((hi - lo) * 4);
                let staged_output = client.empty((hi - lo) * 4);
                let scratch: Vec<_> = scratch_words(width, rows)?
                    .iter()
                    .map(|n| client.empty(n * 4))
                    .collect();
                let status = client.create_from_slice(u32::as_bytes(&[0]));
                let binding = if residual {
                    RmsInput::Residual {
                        input: &staged_input,
                        prior: &staged_prior,
                        residual: &staged_residual,
                    }
                } else {
                    RmsInput::Direct(&staged_input)
                };
                launch_input(
                    &client,
                    &scratch,
                    binding,
                    Some(&gamma),
                    &staged_output,
                    &status,
                    &zero,
                    width,
                    rows,
                    mode,
                    false,
                )?;
                assert_eq!(u32::from_bytes(&read(status)?), &[0]);
                assert_eq!(
                    &actual[lo * 4..hi * 4],
                    &read(staged_output)?[..],
                    "width={width} groups={groups} first={first}"
                );
                if let Some(r) = &actual_residual {
                    assert_eq!(&r[lo * 4..hi * 4], &read(staged_residual)?[..]);
                }
            }
        }
        // Independent invalid input (inverse) and invalid gamma (tail) must
        // add the same error bit without clearing an unrelated sticky error.
        use crate::program_kernels::{NONFINITE_VALUE, VIEW_OUT_OF_BOUNDS};
        for (passes, bad_input) in [(1, true), (2, true), (2, false), (3, true), (3, false)] {
            if passes == 3 && !cfg!(target_os = "linux") {
                continue;
            }
            let mut input = [1.0; 128];
            let mut gamma = [1.0; 128];
            if bad_input {
                input[31] = f32::from_bits(0x3f800001);
            } else {
                gamma[127] = f32::INFINITY;
            }
            let (mode, gamma) = if passes == 1 {
                (Gamma::Unit, None)
            } else {
                (Gamma::DirectF32AfterBf16, Some(upload(&gamma)))
            };
            let status = client.create_from_slice(u32::as_bytes(&[VIEW_OUT_OF_BOUNDS]));
            let submit = if passes == 2 { launch_two_pass } else { launch };
            #[cfg(target_os = "linux")]
            let submit = if passes == 3 { launch_native } else { submit };
            submit(
                &client,
                &client.empty(4),
                RmsInput::Direct(&upload(&input)),
                gamma.as_ref(),
                &client.empty(128 * 4),
                &status,
                &zero,
                128,
                1,
                mode,
            )?;
            assert_eq!(
                u32::from_bytes(&read(status)?),
                &[VIEW_OUT_OF_BOUNDS | NONFINITE_VALUE]
            );
        }
        client
            .memory_cleanup()
            .map_err(|e| Error::State(format!("RMS region cleanup: {e}")))?;
        Ok(())
    }
}
