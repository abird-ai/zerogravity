# Q1 source format

- Q1_0: 128 values / 18 bytes. Little-endian F16 base, LSB-first
  sign bits (clear = −1).
- TQ1_0: 256 / 54. Five trits per byte in 32- and 16-byte stripes,
  four per byte in the last four bytes, then F16 base.
- IQ1_S/M: 256 / 50 or 56. Signed grids and ±1/8 shifts. S uses
  a leading F16 base; M splits it over four subscale words.

[Packed layouts](../low_bit.rs) · [importance grids](../iq.rs).
All multibyte fields little-endian. Use the checked [decoder](../mod.rs)
for byte extents and nonfinite refusals. Unknown variants stay unsupported.

Shared metadata authority: [StoredTensorEncoding](../../../../zerogravity-core/src/encoding.rs).
Execution/qualification: [format matrix](../../../../../.agents/plans/pipeline-composition/FORMATS.md).
