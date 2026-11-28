//! Optional SDK host: stdout carries protocol; diagnostics belong on stderr.
use zerogravity::{Service, mcp::Server};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let service = Service::embedded().await?;
    let result = Server::new(service.client()).serve_stdio().await;
    let shutdown = service.shutdown().await;
    result?;
    shutdown?;
    Ok(())
}
