//! Bounded storage check for word-per-code projection diagnostics.
//! Production admission belongs to the source and resident providers.
use super::activation::ActivationLayout;
use zerogravity_core::encoding::{
    QuantScheme::*,
    StoredTensorEncoding::{self, Quantized},
};
use zerogravity_core::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BatchStorage {
    pub packed_bytes: usize,
    pub scale_words: usize,
    pub offset_words: usize,
    pub code_words: usize,
    pub output_words: usize,
}

impl BatchStorage {
    pub(super) fn validate(
        self,
        kind: StoredTensorEncoding,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<()> {
        if !super::ProjectionFormat::new(kind)?.dot.has_word_rows() {
            return Err(Error::Unsupported(
                "word projection diagnostic codec".into(),
            ));
        }
        if !(1..=8192).contains(&rows)
            || !(1..=8192).contains(&cols)
            || !(1..=8).contains(&batch)
            || (kind == Quantized(Q4_0) && !rows.is_multiple_of(8))
        {
            return Err(Error::Limit("source batch geometry".into()));
        }
        let l = ActivationLayout::new(kind, cols, rows)?;
        // Q4_0 stages only nibbles. The other dots keep the source header.
        let stride = if kind == Quantized(Q4_0) {
            16
        } else {
            kind.block().1 as usize
        };
        // The diagnostic limits above bound every product below u32::MAX.
        let packed_bytes = l.weight_count * stride;
        if packed_bytes > 32 * 1024 * 1024 {
            return Err(Error::Limit("source matrix budget".into()));
        }
        let scale_words = l.composite_count * batch;
        let expected = Self {
            packed_bytes,
            scale_words,
            offset_words: if l.with_bias { scale_words } else { 0 },
            code_words: batch * cols,
            output_words: batch * rows,
        };
        if self != expected {
            return Err(Error::Malformed(
                "source batch packed/input/output extent".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_q4_and_q6_batch_geometry_refuses_foreign_shapes() {
        let q4 = BatchStorage {
            packed_bytes: 64 * 2 * 20,
            scale_words: 2 * 64 * 2,
            offset_words: 2 * 64 * 2,
            code_words: 2 * 64,
            output_words: 2 * 64,
        };
        let q6 = BatchStorage {
            packed_bytes: 64 * 210,
            scale_words: 8 * 64,
            offset_words: 0,
            code_words: 8 * 256,
            output_words: 8 * 64,
        };
        for (scheme, cols, batch, storage) in [
            (Q4_1, 64, 2, q4),
            (
                Q4_0,
                64,
                2,
                BatchStorage {
                    packed_bytes: 64 * 2 * 16,
                    offset_words: 0,
                    ..q4
                },
            ),
            (Q6K, 256, 8, q6),
            (
                Q4K,
                256,
                8,
                BatchStorage {
                    packed_bytes: 64 * 144,
                    offset_words: 8 * 64,
                    ..q6
                },
            ),
            (
                Q5K,
                256,
                8,
                BatchStorage {
                    packed_bytes: 64 * 176,
                    offset_words: 8 * 64,
                    ..q6
                },
            ),
        ] {
            let kind = Quantized(scheme);
            storage.validate(kind, 64, cols, batch).unwrap();
            assert!(storage.validate(kind, 0, cols, batch).is_err());
            assert!(storage.validate(kind, 64, cols + 1, batch).is_err());
            assert!(storage.validate(kind, 64, cols, 9).is_err());
            for bad in [
                BatchStorage {
                    offset_words: if storage.offset_words == 0 { 1 } else { 0 },
                    ..storage
                },
                BatchStorage {
                    packed_bytes: storage.packed_bytes - 1,
                    ..storage
                },
                BatchStorage {
                    packed_bytes: usize::MAX,
                    ..storage
                },
                BatchStorage {
                    code_words: storage.code_words - 1,
                    ..storage
                },
            ] {
                assert!(bad.validate(kind, 64, cols, batch).is_err());
            }
        }
        assert!(q4.validate(Quantized(Q4_0), 65, 64, 2).is_err());
    }

    #[test]
    fn finite_source_q8_batch_geometry_and_exact_scales() {
        let validate = |rows, cols, batch, packed_bytes, scale_words, code_words, output_words| {
            BatchStorage {
                packed_bytes,
                scale_words,
                offset_words: 0,
                code_words,
                output_words,
            }
            .validate(Quantized(Q8_0), rows, cols, batch)
        };
        assert!(validate(64, 64, 2, 64 * 2 * 34, 2 * 64 * 2, 2 * 64, 2 * 64).is_ok());
        assert!(validate(64, 64, 4, 64 * 2 * 34, 4 * 64 * 2, 4 * 64, 4 * 64).is_ok());
        for (rows, cols, batch, weights, scales, input, output) in [
            (0, 64, 2, 0, 0, 0, 0),
            (64, 65, 2, 64 * 2 * 34, 2 * 64 * 2, 2 * 65, 2 * 64),
            (64, 64, 0, 64 * 2 * 34, 0, 0, 0),
            (64, 64, 9, 64 * 2 * 34, 9 * 64 * 2, 9 * 64, 9 * 64),
            (64, 64, 2, 64 * 2 * 34 - 1, 2 * 64 * 2, 2 * 64, 2 * 64),
            (64, 64, 2, 64 * 2 * 34, 2 * 64 * 2 - 1, 2 * 64, 2 * 64),
            (64, 64, 2, 64 * 2 * 34, 2 * 64 * 2, 2 * 64 - 1, 2 * 64),
            (64, 64, 2, 64 * 2 * 34, 2 * 64 * 2, 2 * 64, 2 * 64 - 1),
            (
                8192,
                8192,
                8,
                8192 * 256 * 34,
                8 * 8192 * 256,
                8 * 8192,
                8 * 8192,
            ),
        ] {
            assert!(
                validate(rows, cols, batch, weights, scales, input, output).is_err(),
                "invalid B{batch} Q8 projection accepted"
            );
        }
    }
}
