//! Serialized native selection around the existing synchronous presentations.
use super::host::{Bootstrap, Options, Owner};
use crate::control_host::Stop;
use std::sync::atomic::Ordering;
use zerogravity::{Error, Result, client::ControlClient};

pub(crate) struct UiOptions(Options);

impl UiOptions {
    /// Separate host selectors from presentation options without reading host configuration.
    pub(crate) fn parse(
        args: &[String],
        selection: Option<(&str, &str)>,
        offline: bool,
    ) -> Result<(Self, Vec<String>)> {
        let mut host = Vec::new();
        let mut presentation = Vec::new();
        let mut arguments = args.iter();
        while let Some(argument) = arguments.next() {
            let (flag, inline) = argument
                .split_once('=')
                .map_or((argument.as_str(), false), |(flag, _)| (flag, true));
            match flag {
                "--embedded" => host.push(argument.clone()),
                "--connect" | "--endpoint" | "--instance" | "--allow" => {
                    host.push(argument.clone());
                    if !inline {
                        host.push(arguments.next().cloned().ok_or_else(|| {
                            Error::Malformed("UI host option requires a value".into())
                        })?);
                    }
                }
                _ => presentation.push(argument.clone()),
            }
        }
        let selection = selection
            .map(|(flag, value)| match flag {
                "--config" => Ok(("--config", value.to_owned())),
                "--profile" => Ok(("--profile", value.to_owned())),
                _ => Err(Error::Malformed("invalid UI configuration selector".into())),
            })
            .transpose()?;
        Ok((
            Self(Options::parse_ui(host, selection, offline)?),
            presentation,
        ))
    }
}

pub(crate) enum UiClient {
    Embedded {
        client: zerogravity::client::Client,
    },
    Attached {
        control: ControlClient,
        handle: tokio::runtime::Handle,
    },
}

/// Keep one reactor and the original owner alive until the synchronous UI joins.
pub(crate) fn run_ui(
    options: UiOptions,
    stop: Stop,
    run: impl FnOnce(UiClient, Stop) -> Result<()> + Send + 'static,
) -> Result<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async move {
        let cancel = stop.flag();
        let Some(bootstrap) = options.0.bootstrap(&cancel).await? else {
            return Ok(());
        };
        let (mut owner, client) = match bootstrap {
            Bootstrap::Attached(control) => (
                None,
                UiClient::Attached {
                    control,
                    handle: tokio::runtime::Handle::current(),
                },
            ),
            Bootstrap::Reserved(bound) => {
                let (owner, _) = Owner::create(&options.0, Some(bound)).await?;
                let client = owner.client();
                (Some(owner), UiClient::Embedded { client })
            }
            Bootstrap::Embedded => {
                let (owner, _) = Owner::create(&options.0, None).await?;
                let client = owner.client();
                (Some(owner), UiClient::Embedded { client })
            }
        };
        // Construction itself is joined; cancellation never drops a partially created owner.
        if cancel.load(Ordering::Acquire) {
            return match owner.as_mut() {
                Some(owner) => owner.cleanup().await,
                None => Ok(()),
            };
        }
        let mut ui = tokio::task::spawn_blocking(move || run(client, stop));
        let result = tokio::select! {
            result = &mut ui => joined(result),
            result = async {
                match owner.as_mut() {
                    Some(owner) => owner.stopped().await,
                    None => std::future::pending().await,
                }
            } => {
                cancel.store(true, Ordering::Release);
                let primary = result.and_then(|()| Err(Error::State(
                    "native host stopped unexpectedly".into(),
                )));
                let cleanup = joined(ui.await);
                crate::control_host::combine(primary, cleanup)
            },
        };
        let cleanup = match owner.as_mut() {
            Some(owner) => owner.cleanup().await,
            None => Ok(()),
        };
        crate::control_host::combine(result, cleanup)
    })
}

fn joined(result: std::result::Result<Result<()>, tokio::task::JoinError>) -> Result<()> {
    result.map_err(|error| Error::State(format!("UI host failed: {error}")))?
}
