# Q3 source format

- Q3_K: 256 values / 110 bytes. Separate high plane, low pairs,
  sixteen signed six-bit subscales and a trailing F16 base.
- IQ3_XXS/S: 256 / 98 or 110. Paired four-value grids per sign
  byte; XXS reconstructs the parity sign, S carries it explicitly.

[Packed layouts](../low_bit.rs) · [importance grids](../iq.rs).
All multibyte fields little-endian. Use the checked [decoder](../mod.rs)
for byte extents and nonfinite refusals. Unknown variants stay unsupported.

Shared metadata authority: [StoredTensorEncoding](../../../../zerogravity-core/src/encoding.rs).
Execution/qualification: [format matrix](../../../../../.agents/plans/pipeline-composition/FORMATS.md).
