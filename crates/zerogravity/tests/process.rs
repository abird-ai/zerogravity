//! Delayed native publication keeps the original lock through Service cleanup.
#![cfg(all(
    feature = "native",
    any(target_os = "linux", target_os = "macos", windows)
))]

#[path = "support/process.rs"]
mod support;

#[cfg(unix)]
use std::os::unix::{
    fs::{MetadataExt, PermissionsExt},
    net::UnixListener,
};
use support::{Fixture, bounded};
use zerogravity::{
    Service,
    client::ControlClient,
    native::{Error, Server},
};

#[tokio::test]
async fn reserved_endpoint_keeps_one_owner_until_service_cleanup_finishes() {
    let fixture = Fixture::new();
    let bound = bounded(fixture.endpoint.bind()).await.unwrap();
    assert_eq!(bound.endpoint(), &fixture.endpoint);
    let ownership = bound.ownership();
    assert!(matches!(
        bounded(fixture.endpoint.bind()).await,
        Err(Error::Protocol("endpoint_busy"))
    ));

    // Construction follows reservation; publication consumes that exact lease.
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let mut host = bounded(Server::new(client.clone()).serve_bound(bound))
        .await
        .unwrap();
    let attached = bounded(ControlClient::connect(&fixture.endpoint))
        .await
        .unwrap();
    assert_eq!(
        attached.service_id(),
        client.restricted(Default::default()).service_id()
    );
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(10), host.stopped())
            .await
            .is_err()
    );
    bounded(ControlClient::connect(&fixture.endpoint))
        .await
        .unwrap();
    host.request_shutdown();
    bounded(host.stopped()).await.unwrap();
    #[cfg(unix)]
    assert!(!fixture.endpoint.path().exists());
    assert!(!client.inspect().unwrap().runtime.status.closed);
    assert!(matches!(
        bounded(fixture.endpoint.bind()).await,
        Err(Error::Protocol("endpoint_busy"))
    ));
    drop(host);
    bounded(service.shutdown()).await.unwrap();
    assert!(client.inspect().unwrap().runtime.status.closed);
    drop(ownership);
    drop(bounded(fixture.endpoint.bind()).await.unwrap());
    assert!(
        bounded(ControlClient::connect(&fixture.endpoint))
            .await
            .is_err()
    );
}

#[cfg(windows)]
#[tokio::test]
async fn attach_refuses_a_pipe_without_the_private_descriptor() {
    use tokio::net::windows::named_pipe::ServerOptions;
    let fixture = Fixture::new();
    // The canonical name is not a credential: the default pipe ACL is not
    // our protected DACL. Refuse before any discovery request is written.
    let _foreign = ServerOptions::new()
        .first_pipe_instance(true)
        .create(fixture.endpoint.path())
        .unwrap();
    assert!(matches!(
        bounded(ControlClient::connect(&fixture.endpoint)).await,
        Err(Error::Io {
            kind: std::io::ErrorKind::PermissionDenied,
            ..
        })
    ));
    assert!(fixture.endpoint.bind().await.is_err());
}

#[cfg(unix)]
#[tokio::test]
async fn stale_reservation_reclaims_safely_and_delayed_publication_refuses_replacement() {
    let fixture = Fixture::new();
    let stale = UnixListener::bind(fixture.endpoint.path()).unwrap();
    std::fs::set_permissions(
        fixture.endpoint.path(),
        std::fs::Permissions::from_mode(0o600),
    )
    .unwrap();
    drop(stale);
    let bound = bounded(fixture.endpoint.bind()).await.unwrap();
    let ownership = bound.ownership();
    std::fs::remove_file(fixture.endpoint.path()).unwrap();
    let replacement = UnixListener::bind(fixture.endpoint.path()).unwrap();
    std::fs::set_permissions(
        fixture.endpoint.path(),
        std::fs::Permissions::from_mode(0o600),
    )
    .unwrap();
    let inode = std::fs::metadata(fixture.endpoint.path()).unwrap().ino();
    let service = Service::embedded().await.unwrap();
    assert!(matches!(
        bounded(Server::new(service.client()).serve_bound(bound)).await,
        Err(Error::Protocol("endpoint_socket_replaced"))
    ));
    assert_eq!(
        std::fs::metadata(fixture.endpoint.path()).unwrap().ino(),
        inode
    );
    assert!(matches!(
        bounded(fixture.endpoint.bind()).await,
        Err(Error::Protocol("endpoint_busy"))
    ));
    bounded(service.shutdown()).await.unwrap();
    drop(ownership);
    assert_eq!(
        std::fs::metadata(fixture.endpoint.path()).unwrap().ino(),
        inode
    );
    drop(replacement);
}
