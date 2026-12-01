//! Plaintext inference exposure; explicit binds and independent optional bearer auth.
use crate::{Error, Result};
use std::net::SocketAddr;

/// One cold policy for every HTTP inference entrypoint. Ordinary explicit
/// network binds are allowed; sensitive diagnostic responses stay local.
pub fn validate_listener(address: SocketAddr, key: Option<&str>, details: bool) -> Result<()> {
    validate_key(key)?;
    if details && key.is_none() {
        return Err(Error::InvalidInput(
            "Detailed HTTP errors require explicit bearer authentication; configure an API key."
                .into(),
        ));
    }
    if details && !address.ip().is_loopback() {
        return Err(Error::InvalidInput("Detailed HTTP errors require a loopback listener; disable diagnostic responses for network exposure.".into()));
    }
    Ok(())
}

/// Presentation-neutral advisory; never prints or contains credentials.
pub fn exposure_warning(address: SocketAddr, authenticated: bool) -> Option<&'static str> {
    if address.ip().is_loopback() {
        None
    } else if authenticated {
        Some(
            "Network inference listener uses plaintext HTTP; bearer credentials and requests are unencrypted. Use a trusted network or TLS reverse proxy.",
        )
    } else {
        Some(
            "Network inference listener uses plaintext HTTP without authentication. Anyone who can reach it can submit requests. Use a trusted network or configure authentication and TLS.",
        )
    }
}

/// Validate optional inference bearer syntax before listener or source effects.
pub fn validate_key(key: Option<&str>) -> Result<()> {
    if key.is_some_and(|key| {
        key.is_empty() || key.len() > 1024 || !key.bytes().all(|b| b.is_ascii_graphic())
    }) {
        return Err(Error::InvalidInput(
            "bearer token must be 1..=1024 visible ASCII bytes".into(),
        ));
    }
    Ok(())
}
