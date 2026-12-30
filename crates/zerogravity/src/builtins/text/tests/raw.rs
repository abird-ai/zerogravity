//! Raw completion controls shared by private CPU delivery tests.
use super::ResponseEvent;
#[cfg(feature = "serve")]
use super::{PARIS, wire};
use crate::{
    Runtime,
    run::{TaskTarget, TextControls, TextTask},
};
use std::time::Instant;
use zerogravity_engine::output::OutputStream;

type Check<T = ()> = Result<T, Box<dyn std::error::Error>>;
pub(super) const ALIAS: &str = "private-raw";

pub(super) fn submit(runtime: &Runtime, input: &str, limit: usize) -> Check<Box<dyn OutputStream>> {
    Ok(runtime.submit_task(TextTask {
        target: TaskTarget::Model(ALIAS),
        input,
        controls: TextControls {
            observe_tokens: true,
            ..TextControls::new(limit.try_into()?)
        },
    })?)
}

pub(super) fn complete(runtime: &Runtime, input: &str, limit: usize) -> Check<serde_json::Value> {
    let start = Instant::now();
    drain(submit(runtime, input, limit)?, start)
}

pub(super) fn drain(
    mut request: Box<dyn OutputStream>,
    start: Instant,
) -> Check<serde_json::Value> {
    let mut ids = Vec::new();
    let mut text = String::new();
    let mut first = None;
    loop {
        match request.next()? {
            Some(ResponseEvent::TokenText { text: delta, token }) => {
                first.get_or_insert_with(|| start.elapsed().as_secs_f64());
                assert_eq!(token.index, ids.len());
                ids.push(token.id);
                text.push_str(&delta);
            }
            Some(ResponseEvent::Done {
                output,
                prompt_tokens,
                cached_prompt_tokens: 0,
                completion_tokens,
                reasoning_tokens: 0,
                finish_reason,
            }) => {
                assert_eq!(text, output);
                assert_eq!(completion_tokens, ids.len());
                assert!(request.next()?.is_none());
                return Ok(
                    serde_json::json!({"prompt":prompt_tokens,"ids":ids,"output":text,"finish":finish_reason,"first":first,"elapsed":start.elapsed().as_secs_f64()}),
                );
            }
            Some(ResponseEvent::Error(e)) => return Err(e.into()),
            _ => panic!("missing token or terminal usage"),
        }
    }
}

#[cfg(feature = "serve")]
pub(super) fn http_completion(
    runtime: &Runtime,
    prompt: &str,
    limit: usize,
    observe_tokens: bool,
) -> Check<serde_json::Value> {
    use std::io::BufReader;
    let server = runtime
        .server()
        .bind(([127, 0, 0, 1], 0).into())
        .enable_per_request_metrics(observe_tokens)
        .build()?
        .start()?;
    let mut body = serde_json::json!({"model":ALIAS,"prompt":prompt,"max_tokens":limit});
    if observe_tokens {
        body["return_token_ids"] = serde_json::json!(true);
    }
    let mut input = BufReader::new(wire::connect(
        server.local_addr(),
        "/v1/completions",
        &body,
        "raw",
    ));
    let head = wire::headers(&mut input);
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    let doc = serde_json::from_reader(input);
    server.shutdown()?;
    Ok(doc?)
}

#[cfg(feature = "serve")]
pub(super) fn check_http(runtime: &Runtime) -> Check {
    let doc = http_completion(runtime, PARIS, 8, false)?;
    assert_eq!(doc["choices"][0]["text"], "Paris");
    assert_eq!(doc["choices"][0]["finish_reason"], "stop");
    assert_eq!(doc["usage"], super::uncached_usage(19, 1));
    Ok(())
}
