use super::kernels::apply_copy_rows;
use crate::program_kernels::{NONFINITE_VALUE, VIEW_OUT_OF_BOUNDS};
use cubecl::{prelude::*, server::Handle};

#[test]
#[ignore = "physical HIP broadcast rotary differential"]
fn repeated_trig_span_rotates_each_members_own_heads() {
    assert_eq!(std::env::var("ZG_SOURCE_GDN_GFX1151").as_deref(), Ok("1"));
    let device = cubecl::device::AmdDevice::new(0);
    let physical = cubecl::hip::preflight_physical(device.clone()).unwrap();
    assert_eq!(physical.pci_address, Some("0000:c6:00.0".parse().unwrap()));
    let client = cubecl::Device::Hip(device).client();
    let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let arg = |h: &Handle, n| unsafe { BufferArg::from_raw_parts(h.clone(), n) };
    const WIDTH: usize = 256;
    const HALF: usize = 32;
    for (copies, tokens, heads, fault) in [(1, 8, 2, false), (8, 47, 8, false), (2, 3, 2, true)] {
        let elements = copies * tokens * heads * WIDTH;
        let mut input: Vec<_> = (0..elements).map(|i| (1 + i % 251) as f32).collect();
        input[elements - 1] = if fault {
            f32::from_bits(0x3f800001)
        } else {
            -0.0
        };
        let trig: Vec<_> = (0..tokens * HALF)
            .flat_map(|i| {
                if (i / HALF + i % HALF).is_multiple_of(2) {
                    [0., 1.]
                } else {
                    [1., 0.]
                }
            })
            .collect();
        let mut expected = input.clone();
        for (h, head) in expected.chunks_exact_mut(WIDTH).enumerate() {
            for p in 0..HALF {
                if (h / heads % tokens + p) % 2 == 1 {
                    (head[p], head[p + HALF]) = (-head[p + HALF], head[p]);
                }
            }
        }
        let source = upload(&input);
        let angles = upload(&trig);
        let output = upload(&vec![f32::NAN; elements]);
        let status = client.create_from_slice(u32::as_bytes(&[VIEW_OUT_OF_BOUNDS]));
        unsafe {
            apply_copy_rows::launch_unchecked(
                &client,
                CubeCount::Static(
                    (tokens * heads * (WIDTH - HALF)).div_ceil(32) as u32,
                    copies as u32,
                    1,
                ),
                CubeDim::new_1d(32),
                arg(&source, elements),
                arg(&angles, trig.len()),
                arg(&output, elements),
                arg(&status, 1),
                WIDTH,
                heads,
                HALF,
            );
        }
        assert_eq!(
            u32::from_bytes(&client.read_one(status).unwrap()),
            [VIEW_OUT_OF_BOUNDS | if fault { NONFINITE_VALUE } else { 0 }]
        );
        let bytes = client.read_one(output).unwrap();
        assert!(
            &bytes[..] == f32::as_bytes(&expected),
            "{copies}x{tokens}x{heads}"
        );
    }
}
