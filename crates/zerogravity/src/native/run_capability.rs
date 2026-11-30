//! Private authority to signal one original response-owned run. Never log its token.
use crate::client::adapter::RunRef;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct RunCapability<R = RunRef> {
    pub reference: R,
    pub cancel_token: CancelToken,
}

#[derive(Clone, Copy, schemars::JsonSchema)]
#[schemars(with = "String")]
pub(super) struct CancelToken([u8; 32]);

impl CancelToken {
    pub(super) fn random() -> std::io::Result<Self> {
        let mut entropy = [0; 16];
        getrandom::fill(&mut entropy)
            .map_err(|_| std::io::Error::other("run capability unavailable"))?;
        let mut hex = [0; 32];
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        for (pair, byte) in hex.chunks_exact_mut(2).zip(entropy) {
            pair[0] = DIGITS[usize::from(byte >> 4)];
            pair[1] = DIGITS[usize::from(byte & 15)];
        }
        Ok(Self(hex))
    }

    pub(super) fn parse(text: &str) -> Option<Self> {
        let hex: [u8; 32] = text.as_bytes().try_into().ok()?;
        hex.iter()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            .then_some(Self(hex))
    }

    pub(super) fn matches(self, other: Self) -> bool {
        self.0
            .iter()
            .zip(other.0)
            .fold(0, |diff, (a, b)| diff | (a ^ b))
            == 0
    }
}

impl Serialize for CancelToken {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(std::str::from_utf8(&self.0).expect("canonical hex token"))
    }
}

impl<'de> Deserialize<'de> for CancelToken {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = std::borrow::Cow::<'de, str>::deserialize(deserializer)?;
        Self::parse(&text).ok_or_else(|| serde::de::Error::custom("invalid run capability"))
    }
}
