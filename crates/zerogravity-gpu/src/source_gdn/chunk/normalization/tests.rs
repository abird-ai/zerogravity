use super::*;
use cubecl::server::Handle;

#[test]
#[ignore = "physical chunk normalization differential on approved X2 gfx1151 only"]
fn chunk_normalize_plane32_matches_scalar() {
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
    let arg = |h: &Handle, n| unsafe { BufferArg::from_raw_parts(h.clone(), n) };

    for (rows, heads, fault) in [
        (1usize, 16usize, None),
        (47, 16, None),
        (64, 48, None),
        (31, 32, Some((0usize, 0x3f80_0001))), // finite, not widened BF16
        (63, 48, Some((1, 0x3f80_0001))),      // same fault on K alone
        (33, 32, Some((1, 0x7f7f_0000))),      // valid BF16; square overflows, output finite
        (2, 16, Some((1, 0x7f80_0000))),       // infinity
    ] {
        let n = rows * heads * 128;
        let padded = 64 * heads * 128;
        let mut vectors = [0, 79].map(|offset| {
            (offset..offset + n)
                .map(|i| {
                    let i = i as u32;
                    f32::from_bits(
                        ((i % 2) << 31) | ((111 + i % 29) << 23) | ((31 * i % 127) << 16),
                    )
                })
                .collect::<Vec<_>>()
        });
        // Reassociation changes output[0]: Q's within-group fold and K's
        // four-block partial each lose unit squares next to 4096^2.
        vectors[0][..128].fill(0.0);
        vectors[0][..34].fill(1.0);
        vectors[0][0] = 4096.0;
        vectors[0][127] = -0.0;
        vectors[1][..128].fill(0.0);
        vectors[1][0] = 4096.0;
        for d in [1, 32, 64, 96] {
            vectors[1][d] = 1.0;
        }
        vectors[1][127] = f32::from_bits(0x0001_0000);
        if let Some((field, bits)) = fault {
            vectors[field][n - 1] = f32::from_bits(bits);
        }
        let seed = if rows == 47 { 0u32 } else { 0x40 };
        let expected_status = seed | if fault.is_none() { 0 } else { NONFINITE_VALUE };
        let [scalar, parallel] = [false, true].map(|plane| {
            let inputs = vectors.each_ref().map(|v| upload(v));
            let poison = if plane { -37.0f32 } else { 19.0 };
            let out = [(); 2].map(|_| upload(&vec![poison; padded + 128]));
            let status = client.create_from_slice(u32::as_bytes(&[seed]));
            let launch = if plane {
                normalize_plane32::launch_unchecked
            } else {
                super::super::normalize::launch_unchecked
            };
            let cubes = if plane { heads * 64 } else { heads * 64 / 32 };
            unsafe {
                launch(
                    &client,
                    CubeCount::Static(cubes as u32, 1, 1),
                    CubeDim::new_1d(32),
                    arg(&inputs[0], n),
                    arg(&inputs[1], n),
                    arg(&out[0], padded),
                    arg(&out[1], padded),
                    arg(&status, 1),
                    rows as u32,
                    heads,
                );
            }
            assert_eq!(
                read(status),
                [expected_status],
                "plane={plane} fault={fault:?}"
            );
            for (input, data) in inputs.into_iter().zip(&vectors) {
                assert!(
                    read(input).into_iter().eq(data.iter().map(|x| x.to_bits())),
                    "input mutated"
                );
            }
            out.map(|h| {
                let mut bits = read(h);
                assert!(
                    bits[padded..].iter().all(|&b| b == poison.to_bits()),
                    "overrun"
                );
                bits.truncate(padded);
                for head in bits.chunks_exact(64 * 128) {
                    assert!(
                        head[rows * 128..].iter().all(|&b| b == 0),
                        "nonzero padding"
                    );
                }
                bits
            })
        });
        assert_eq!(parallel[0][0], 0x3db5_04e9, "Q ordered groups + scale");
        assert_eq!(parallel[1][0], 0x3f80_0000, "K ordered blocks");
        assert_eq!(parallel[0][127], (-0.0f32).to_bits());
        assert_eq!(parallel[1][127], 16, "retained FP32 subnormal");
        for ((field, a), b) in ["Q", "K"].into_iter().zip(scalar).zip(parallel) {
            for (i, (a, b)) in a.into_iter().zip(b).enumerate() {
                assert_eq!(a, b, "rows={rows} heads={heads} {field}[{i}]");
            }
        }
    }
}
