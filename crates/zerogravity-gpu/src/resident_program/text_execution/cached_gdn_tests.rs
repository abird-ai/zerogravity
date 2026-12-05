use super::math::{arg, dim, grid};
use crate::{
    program_kernels::NONFINITE_VALUE, source_sigmoid as sig, source_standalone_exp::normal_vector,
};
use cubecl::prelude::*;

#[test]
#[ignore = "physical cached GDN coefficient-call differential on approved X2 gfx1151"]
fn independent_coefficient_calls_match_private_rows() {
    assert_eq!(std::env::var("ZG_SOURCE_GDN_GFX1151").as_deref(), Ok("1"));
    let pci = std::path::Path::new("/sys/bus/pci/devices/0000:c6:00.0");
    for (field, expected) in [("vendor", "0x1002"), ("device", "0x1586")] {
        assert_eq!(
            std::fs::read_to_string(pci.join(field)).unwrap().trim(),
            expected
        );
    }
    let device = cubecl::device::AmdDevice::new(0);
    let physical = cubecl::hip::preflight_physical(device.clone()).unwrap();
    assert_eq!(physical.pci_address, Some("0000:c6:00.0".parse().unwrap()));
    let client = cubecl::Device::Hip(device).client();
    let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let read = |h| u32::from_bytes(&client.read_one(h).unwrap()).to_vec();
    let [normal, sigmoid, ..] = super::tables();
    let normal = client.create_from_slice(&normal);
    let sigmoid = client.create_from_slice(&sigmoid);
    let poison = -918.0f32;

    for heads in [16usize, 32, 48] {
        for lanes in [2usize, 4, 8] {
            for fault in [false, true] {
                let n = heads * lanes;
                let mut input: Vec<_> = (0..n)
                    .map(|i| ((17 * i % 251) as f32 - 125.0) / 16.0)
                    .collect();
                let mut logs: Vec<_> = (0..n).map(|i| -((19 * i % 257) as f32) / 97.0).collect();
                if fault {
                    input[n - 1] = f32::from_bits(1); // not widened BF16
                    logs[n - 1] = -88.0;
                }
                let seed = if lanes == 4 { 0u32 } else { 0x40 };
                let run = |beta_in: &[f32], log_in: &[f32], members: usize, grouped: bool| {
                    let n = heads * members;
                    let input = upload(beta_in);
                    let logs = upload(log_in);
                    let statuses =
                        [(); 2].map(|_| client.create_from_slice(u32::as_bytes(&[seed])));
                    let shifted = client.empty(n * 8);
                    let [beta, decay] = [(); 2].map(|_| upload(&vec![poison; n + 32]));
                    let batches =
                        || CubeCount::Static(heads.div_ceil(32) as u32, members as u32, 1);
                    unsafe {
                        if grouped {
                            sig::call_shift::launch_unchecked(
                                &client,
                                grid(n),
                                dim(),
                                arg(&input, n),
                                arg(&sigmoid, 72),
                                arg(&shifted, n),
                                n as u32,
                            );
                            sig::call::launch_unchecked(
                                &client,
                                batches(),
                                dim(),
                                arg(&input, n),
                                arg(&sigmoid, 72),
                                arg(&shifted, n),
                                arg(&beta, n),
                                arg(&statuses[0], 1),
                                heads as u32,
                            );
                        } else {
                            // Independent 1-D primitive, not the new grid-Y sigmoid indexing.
                            assert_eq!(members, 1);
                            sig::sigmoid_shift::launch_unchecked(
                                &client,
                                grid(n),
                                dim(),
                                arg(&input, n),
                                arg(&sigmoid, 72),
                                arg(&shifted, n),
                                heads,
                            );
                            sig::sigmoid::launch_unchecked(
                                &client,
                                grid(n),
                                dim(),
                                arg(&input, n),
                                arg(&sigmoid, 72),
                                arg(&shifted, n),
                                arg(&beta, n),
                                arg(&statuses[0], 1),
                                heads,
                            );
                        }
                        normal_vector::launch_unchecked(
                            &client,
                            batches(),
                            dim(),
                            arg(&logs, n),
                            arg(&normal, 256),
                            arg(&decay, n),
                            arg(&statuses[1], 1),
                            heads,
                        );
                    }
                    let words = [beta, decay].map(|out| {
                        let bits = read(out);
                        assert!(bits[n..].iter().all(|&word| word == poison.to_bits()));
                        bits[..n].to_owned()
                    });
                    (words, statuses.map(|h| read(h)[0]))
                };
                let (actual, flags) = run(&input, &logs, lanes, true);
                let mut expected_flags = [seed; 2];
                for lane in 0..lanes {
                    let row = lane * heads..(lane + 1) * heads;
                    let (expected, private_flags) =
                        run(&input[row.clone()], &logs[row.clone()], 1, false);
                    for op in 0..2 {
                        // Faults must flag, but their unpublished output is unspecified.
                        let count = heads - usize::from(fault && lane + 1 == lanes);
                        assert_eq!(
                            &actual[op][row.start..row.start + count],
                            &expected[op][..count],
                            "heads={heads} lane={lane}/{lanes} op={op} fault={fault}"
                        );
                        expected_flags[op] |= private_flags[op];
                    }
                }
                assert_eq!(flags, expected_flags);
                assert_eq!(flags, [seed | if fault { NONFINITE_VALUE } else { 0 }; 2]);
            }
        }
    }
}
