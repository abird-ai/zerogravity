# CPU source quantization

CPU format homes document operators over authenticated immutable source bytes.
[Source operations](../../source.rs) bind each matrix and its scales.
[Direct batches](../batch.rs) and [verified windows](../gguf.rs) share
immutable row preparation and dot schedules. Group siblings inside one
tile, not tiles inside each projection. Admit only one live activation pack;
direct projections can also use a transient striped copy. Select reduction
by the [logical operation](../../ops.rs), never by the tail length.

- [q1](q1/README.md)
- [q2](q2/README.md)
- [q3](q3/README.md)
- [q4](q4/README.md)
- [q6](q6/README.md)
- [q8](q8/README.md)
- [nvfp4](nvfp4/README.md)

BF16 has a separate [precision home](../../precision/bf16/README.md).
[The format matrix](../../../../../.agents/plans/pipeline-composition/FORMATS.md) separates codec, operator, device
and full-model support. Preserve source identity/backing, exact numerical
profiles, finite-input/output checks and admission before any future extraction.
