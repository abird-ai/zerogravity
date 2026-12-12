//! Bounded exact payload integrity shared by explicit checkpoint and local
//! anonymous image IO. Integrity is not an authentication or restore permit.
use crate::{Error, Result};
use sha2::{Digest, Sha256};
use std::io::{self, Read, Write};

pub(crate) const BUFFER_BYTES: usize = 64 * 1024;
pub const IO_WORKSPACE_BYTES: u64 = 128 * 1024;

struct HashWriter<'a> {
    writer: &'a mut dyn Write,
    hash: Sha256,
    remaining: u64,
}
impl Write for HashWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() as u64 > self.remaining {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint exceeds declared length",
            ));
        }
        let n = self.writer.write(bytes)?;
        self.hash.update(&bytes[..n]);
        self.remaining -= n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

pub(crate) fn write_payload(
    writer: &mut dyn Write,
    payload_bytes: u64,
    write: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<[u8; 32]> {
    let mut hashing = HashWriter {
        writer,
        hash: Sha256::new(),
        remaining: payload_bytes,
    };
    write(&mut hashing)?;
    if hashing.remaining != 0 {
        return Err(Error::Malformed(
            "checkpoint shorter than declared length".into(),
        ));
    }
    Ok(hashing.hash.finalize().into())
}

struct HashReader<'a> {
    reader: io::Take<&'a mut dyn Read>,
    hash: Sha256,
}
impl Read for HashReader<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let n = self.reader.read(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }
}
pub(crate) fn read_payload<T>(
    reader: &mut dyn Read,
    payload_bytes: u64,
    decode: impl FnOnce(&mut dyn Read, u64) -> Result<T>,
) -> Result<(T, [u8; 32])> {
    let mut hashing = HashReader {
        reader: reader.take(payload_bytes),
        hash: Sha256::new(),
    };
    let candidate = decode(&mut hashing, payload_bytes)?;
    if hashing.reader.limit() != 0 {
        return Err(Error::Malformed("checkpoint payload extent differs".into()));
    }
    Ok((candidate, hashing.hash.finalize().into()))
}
