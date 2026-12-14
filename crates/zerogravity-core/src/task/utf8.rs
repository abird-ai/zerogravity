//! Incremental equivalent of lossy UTF-8 decoding of the concatenated bytes.
//! No token, stop or transcript policy. The caller owns the output buffer.

#[derive(Default)]
pub struct Utf8Carry {
    // At most three pending bytes; the fourth completes or rejects a scalar.
    prefix: [u8; 4],
    len: usize,
}

impl Utf8Carry {
    /// Maximum bytes appended by one push and optional terminal flush.
    /// At most three carried bytes and three output bytes per new byte.
    pub fn output_bound(bytes: usize) -> Option<usize> {
        bytes
            .checked_add(1)?
            .checked_mul(char::REPLACEMENT_CHARACTER.len_utf8())
    }

    pub fn push(&mut self, mut bytes: &[u8], out: &mut String) {
        while self.len != 0 && !bytes.is_empty() {
            self.prefix[self.len] = bytes[0];
            match str::from_utf8(&self.prefix[..=self.len]) {
                Ok(s) => {
                    out.push_str(s);
                    self.len = 0;
                }
                Err(e) if e.error_len().is_none() => self.len += 1,
                Err(_) => {
                    // The new byte was not part of the rejected prefix.
                    out.push(char::REPLACEMENT_CHARACTER);
                    self.len = 0;
                    break;
                }
            }
            bytes = &bytes[1..];
        }

        let mut chunks = bytes.utf8_chunks().peekable();
        while let Some(chunk) = chunks.next() {
            out.push_str(chunk.valid());
            let bad = chunk.invalid();
            if bad.is_empty() {
                break;
            }
            // Only an incomplete suffix can still become valid. In particular
            // a real U+FFFD, or a known invalid sequence, never delays output.
            if chunks.peek().is_none()
                && str::from_utf8(bad).is_err_and(|e| e.error_len().is_none())
            {
                self.prefix[..bad.len()].copy_from_slice(bad);
                self.len = bad.len();
            } else {
                out.push(char::REPLACEMENT_CHARACTER);
            }
        }
    }

    /// Flush a truncated final scalar once, including at a tokenless stop.
    pub fn finish(&mut self, out: &mut String) {
        if self.len != 0 {
            out.push(char::REPLACEMENT_CHARACTER);
            self.len = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_incomplete_scalars_wait() {
        let mut carry = Utf8Carry::default();
        let mut text = String::new();
        carry.push(b"\xef\xbf\xbd\xed", &mut text);
        assert_eq!(text, "�");
        // ED A0 cannot be extended into a valid scalar, even before EOF.
        carry.push(b"\xa0\xf0\x9f\xa6", &mut text);
        assert_eq!(text, "���");
        carry.push(b"\x86", &mut text);
        assert_eq!(text, "���🦆");
    }

    #[test]
    fn split_bytes_match_whole_lossy_decode() {
        // Valid replacement, restricted second bytes, overlong, surrogate,
        // invalid continuation, four-byte scalar and a truncated final scalar.
        let bytes = b"A\xef\xbf\xbd\xf0\x80\x80\x80\xed\xa0\x80\xf4\x90\xff\xe2\x82B\xf0\x9f\xa6\x86\xe2\x82";
        let expected = String::from_utf8_lossy(bytes);
        for split in 0..=bytes.len() {
            let mut carry = Utf8Carry::default();
            let mut text = String::new();
            for piece in [&bytes[..split], &[], &bytes[split..]] {
                carry.push(piece, &mut text);
            }
            carry.finish(&mut text);
            carry.finish(&mut text);
            assert_eq!(text, expected, "split {split}");
        }

        let mut carry = Utf8Carry::default();
        let mut text = String::new();
        for byte in bytes {
            let before = text.len();
            carry.push(&[*byte], &mut text);
            assert!(text.len() - before <= Utf8Carry::output_bound(1).unwrap());
        }
        carry.finish(&mut text);
        assert_eq!(text, expected);
    }
}
