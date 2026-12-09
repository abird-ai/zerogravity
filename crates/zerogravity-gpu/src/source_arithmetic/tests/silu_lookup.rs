use crate::{program_kernels::NONFINITE_VALUE, source_activation, source_sleef};
use cubecl::{prelude::*, server::Handle};
use zerogravity_core::numerics::sleef::silu_bf16_words;

#[cube(launch_unchecked)]
fn silu_pair(gates: &[f32], table: &[f32], pairs: &mut [u32]) {
    let i = ABSOLUTE_POS;
    if i < gates.len() {
        let x = gates[i];
        pairs[2usize * i] = u32::reinterpret(source_sleef::silu(x));
        pairs[2usize * i + 1usize] = u32::reinterpret(source_activation::silu_bf16(x, table, true));
    }
}

#[test]
#[ignore = "physical SiLU lookup differential on approved X2 gfx1151 only"]
fn prepared_words_match_source() {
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
    let upload = |v: &[u32]| client.create_from_slice(u32::as_bytes(v));
    let read = |h| u32::from_bytes(&client.read_one(h).unwrap()).to_vec();
    let arg = |h: &Handle, n| unsafe { BufferArg::from_raw_parts(h.clone(), n) };

    let words: Vec<_> = silu_bf16_words().collect();
    assert_eq!(words.len(), 1 << 16);
    let table = client.empty(words.len() * 4);
    unsafe {
        source_activation::fill_silu_table::launch_unchecked(
            &client,
            CubeCount::Static(words.len().div_ceil(32) as u32, 1, 1),
            CubeDim::new_1d(32),
            arg(&table, words.len()),
        );
    }
    assert_eq!(read(table.clone()), words);
    let gates: Vec<_> = (0..=u16::MAX)
        .map(|raw| u32::from(raw) << 16)
        .filter(|&x| f32::from_bits(x).is_finite())
        .collect();
    let input = upload(&gates);
    let n = gates.len();
    let pairs = upload(&[0x7fc0_0000, 0x7fc0_0001].repeat(n));
    unsafe {
        silu_pair::launch_unchecked(
            &client,
            CubeCount::Static(n.div_ceil(32) as u32, 1, 1),
            CubeDim::new_1d(32),
            arg(&input, n),
            arg(&table, words.len()),
            arg(&pairs, 2 * n),
        );
    }
    let pairs = read(pairs);
    assert_eq!(pairs.len(), 2 * n);
    for (&x, pair) in gates.iter().zip(pairs.chunks_exact(2)) {
        let prepared = words[(x >> 16) as usize];
        assert_eq!(
            pair[0], prepared,
            "SiLU({x:08x}): source {:08x} vs cold {prepared:08x}",
            pair[0]
        );
        assert_eq!(
            pair[1], pair[0],
            "SiLU({x:08x}): lookup {:08x} vs source {:08x}",
            pair[1], pair[0]
        );
    }

    // Status belongs to the consumer, not scalar SiLU. Don't compare unpublished invalid outputs.
    let unit = upload(&[1.0f32.to_bits()]);
    let output = client.empty(4);
    for (x, expected) in [
        (0x8001_0000, 0),               // valid negative subnormal
        (0x3f80_0001, NONFINITE_VALUE), // valid high word but not widened BF16
        (0x7f80_0000, NONFINITE_VALUE), // +inf
        (0xff80_0000, NONFINITE_VALUE), // -inf
        (0x7fc1_0000, NONFINITE_VALUE), // NaN
    ] {
        let gate = upload(&[x]);
        let status = upload(&[0x40]);
        unsafe {
            source_activation::gated_rows::launch_unchecked(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                arg(&unit, 1),
                arg(&gate, 1),
                arg(&output, 1),
                arg(&status, 1),
                arg(&table, words.len()),
                false,
                true,
            );
        }
        assert_eq!(read(status), [0x40 | expected], "gate {x:08x} status");
    }
}
