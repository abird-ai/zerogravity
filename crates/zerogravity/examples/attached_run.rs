//! Run a saved SDK `ModelReference` on the existing default host. No local backend.
//! `attached_run MODEL_REF_JSON PROMPT MAX_TOKENS [--start]` prints the complete native result.
#[cfg(any(target_os = "linux", target_os = "macos", windows))]
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    use zerogravity::{Client, ModelReference};

    let args: Vec<_> = std::env::args().skip(1).collect();
    let (reference, prompt, max_tokens, collected) = match args.as_slice() {
        [r, p, n] => (r, p, n, false),
        [r, p, n, mode] if mode == "--start" => (r, p, n, true),
        _ => return Err("usage: attached_run MODEL_REF_JSON PROMPT MAX_TOKENS [--start]".into()),
    };
    let reference: ModelReference = serde_json::from_str(reference)?;
    let max_tokens = max_tokens.parse()?;
    let client = Client::connect_local().await?;
    let model = client.model(reference).await?;
    let run = model
        .run(prompt.as_str())
        .chat(false)
        .max_tokens(max_tokens);
    let output = if collected {
        let mut handle = run.start().await?;
        eprintln!(
            "Accepted foreground request {}",
            handle.reference().request_id
        );
        handle.result().await?
    } else {
        run.await?
    };
    println!("{}", serde_json::to_string(&output)?);
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn main() -> Result<(), &'static str> {
    Err("native attachment requires Linux, macOS or Windows")
}
