# NVFP4 source format

Target: llama.cpp 1.1.1 GGUF v3 type 40, not MXFP4 or a generic
four-bit tensor. [Layout and scale ownership](../../../../../.agents/plans/pipeline-composition/FORMATS.md#external-ggml-scales--not-yet-admitted).
Not yet recognized or executable.

## TODO

- [x] Select the released variant and specify group order, unsigned
  scale codes, doubled E2M1 levels and external F32 scale semantics.
- [ ] Validate little-endian F32 companions and checked row/byte extents.
  Add only that variant's metadata recognition and bounded scalar codec,
  with independent byte fixtures and malformed/truncated/overflow cases.
- [ ] Keep unknown variants `Unsupported`; codec availability alone grants
  no CPU/GPU operator or complete model support.

NVFP4 must retain its actual floating code/scale contract; do not substitute
an integer Q4 codec or invent a scale hierarchy from the family name.

Shared metadata authority: [StoredTensorEncoding](../../../../zerogravity-core/src/encoding.rs).
Execution/qualification: [format matrix](../../../../../.agents/plans/pipeline-composition/FORMATS.md).
