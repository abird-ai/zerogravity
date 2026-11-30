//! Run a saved SDK `ModelReference` on the existing default host. No local backend.
//! `attached_run MODEL_REF_JSON PROMPT MAX_TOKENS` prints the complete native result.
#[cfg(target_os = "linux")]
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    use zerogravity::{Client, ModelReference};

    let args: Vec<_> = std::env::args().skip(1).collect();
    let [reference, prompt, max_tokens] = args.as_slice() else {
        return Err("usage: attached_run MODEL_REF_JSON PROMPT MAX_TOKENS".into());
    };
    let reference: ModelReference = serde_json::from_str(reference)?;
    let max_tokens = max_tokens.parse()?;
    let client = Client::connect_local().await?;
    let model = client.model(reference).await?;
    let output = model
        .run(prompt.as_str())
        .chat(false)
        .max_tokens(max_tokens)
        .await?;
    println!("{}", serde_json::to_string(&output)?);
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() -> Result<(), &'static str> {
    Err("native attachment requires Linux")
}
