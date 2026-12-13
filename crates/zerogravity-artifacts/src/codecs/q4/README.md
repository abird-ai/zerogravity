# Q4 source formats

| Exact variant | Logical elements/block | Bytes/block |
|---|---:|---:|
| `Q4_0` | 32 | 18 |
| `Q4_1` | 32 | 20 |
| `Q4_K` | 256 | 144 |
| `IQ4_NL` | 32 | 18 |
| `IQ4_XS` | 256 | 136 |
| `MXFP4` | 32 | 17 |
| `Q5_0` | 32 | 22 |
| `Q5_1` | 32 | 24 |
| `Q5_K` | 256 | 176 |

[q4.rs](../q4.rs) shares the six-bit scale/minimum layout between
Q4_K and Q5_K. Only Q5_K has a 32-byte high plane before the nibbles.
[low_bit.rs](../low_bit.rs) handles the nonlinear IQ4 levels,
MXFP4 E8M0/E2M1 and Q5_0/Q5_1's 32 high bits. MXFP4 is not NVFP4.
Common byte-length/allocation checks: [codecs](../mod.rs).

Q4_0 low/high nibble order, Q4_1 offset and Q4_K packed local scales/minima
are distinct contracts. Neither bit count nor a shared folder permits conversion.

## TODO

- [ ] Extend independent source fixtures for each variant's scale/sign/offset
  edge cases; retain existing nonfinite-scale and exact-length refusals.
- [ ] Add any further variant only with its own pinned byte contract and
  malformed/truncated/overflow tests; keep other encodings unsupported.
- [ ] Qualify each consuming operator separately from scalar decoding.

Shared metadata authority: [StoredTensorEncoding](../../../../zerogravity-core/src/encoding.rs).
Execution/qualification: [format matrix](../../../../../.agents/plans/pipeline-composition/FORMATS.md).
