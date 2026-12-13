# Q2 source format

- Q2_0: 64 values / 18 bytes. F16 base, four consecutive codes per
  byte, low bits first, levels −1 through 2.
- Q2_K: 256 / 84. Sixteen scale/minimum pairs, two 32-byte code
  stripes, trailing F16 scale and minimum.
- TQ2_0: 256 / 66. Two 32-byte stripes and F16 scale.
- IQ2_XXS/XS/S: 256 / 66, 74 or 82. Distinct grid widths, scales
  and sign packing; XXS/XS reconstruct the parity sign.

[Packed layouts](../low_bit.rs) · [importance grids](../iq.rs).
All multibyte fields little-endian. Use the checked [decoder](../mod.rs)
for byte extents and nonfinite refusals. Unknown variants stay unsupported.

Shared metadata authority: [StoredTensorEncoding](../../../../zerogravity-core/src/encoding.rs).
Execution/qualification: [format matrix](../../../../../.agents/plans/pipeline-composition/FORMATS.md).
