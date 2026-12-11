use zerogravity_engine::Runtime;
use zerogravity_serving::{Error, Server, ingress::IngressLimits, openai::Endpoint};

#[test]
fn cold_builder_reports_configuration_and_unconfigured_runtime_refuses_start() {
    let runtime = Runtime::builder().build().unwrap();
    let address = "127.0.0.1:8080".parse().unwrap();
    let server = Server::builder(runtime.clone())
        .bind(address)
        .build()
        .unwrap();
    assert_eq!(server.address(), address);
    assert_eq!(server.metrics().accepted_requests, 0);
    assert!(matches!(
        server.start(),
        Err(Error::Unsupported(message)) if message == "no text scheduler configured"
    ));
    assert!(!runtime.status().closed);
    // Cold configuration is not a live listener or an actual bound-address receipt.
    let server = Server::builder(runtime.clone()).build().unwrap();
    runtime.shutdown().unwrap();
    assert!(matches!(server.start(), Err(Error::State(_))));
    assert!(Server::builder(runtime).build().is_err());
}

#[test]
fn explicit_network_bind_is_valid_and_unimplemented_endpoints_refuse() {
    let runtime = Runtime::builder().build().unwrap();
    for address in ["0.0.0.0:8080", "[::]:8080", "192.0.2.1:8080"] {
        let address = address.parse().unwrap();
        let server = Server::builder(runtime.clone())
            .bind(address)
            .build()
            .unwrap();
        assert_eq!(server.address(), address);
        assert!(
            server
                .exposure_warning()
                .unwrap()
                .contains("without authentication")
        );
        let authenticated = Server::builder(runtime.clone())
            .bind(address)
            .api_key(Some("fixture-key".into()))
            .build()
            .unwrap();
        assert!(
            authenticated
                .exposure_warning()
                .unwrap()
                .contains("unencrypted")
        );
        assert!(
            Server::builder(runtime.clone())
                .bind(address)
                .api_key(Some("fixture-key".into()))
                .enable_error_details(true)
                .build()
                .is_err()
        );
    }
    assert!(
        Server::builder(runtime)
            .bind("[::1]:8080".parse().unwrap())
            .build()
            .is_ok()
    );
    for endpoint in [
        Endpoint::Health,
        Endpoint::Models,
        Endpoint::Completions,
        Endpoint::ChatCompletions,
        Endpoint::Responses,
        Endpoint::Conversations,
        Endpoint::Embeddings,
        Endpoint::Transcriptions,
        Endpoint::Translations,
        Endpoint::Realtime,
    ] {
        endpoint.require_implemented().unwrap();
    }
    for endpoint in [Endpoint::Speech, Endpoint::Images] {
        assert!(matches!(
            endpoint.require_implemented(),
            Err(Error::Unsupported(_))
        ));
    }
    zerogravity_serving::responses::require_implemented().unwrap();
    use zerogravity_serving::realtime::RealtimeTransport;
    RealtimeTransport::WebSocket.require_implemented().unwrap();
    assert!(RealtimeTransport::WebRtc.require_implemented().is_err());
}

#[test]
fn response_lifetime_is_finite_and_validated_before_listener_start() {
    use std::time::Duration;
    let runtime = Runtime::builder().build().unwrap();
    for seconds in [1, 180, 600, 3600] {
        assert!(
            Server::builder(runtime.clone())
                .response_timeout(Duration::from_secs(seconds))
                .build()
                .is_ok()
        );
    }
    for seconds in [0, 3601, u64::MAX] {
        assert!(matches!(
            Server::builder(runtime.clone())
                .response_timeout(Duration::from_secs(seconds))
                .build(),
            Err(Error::Limit(_))
        ));
    }
}

#[test]
fn ingress_refuses_zero_and_overflow_before_any_server_exists() {
    for limits in [
        IngressLimits {
            connections: 0,
            body_bytes: 1,
            output_bytes: 1,
        },
        IngressLimits {
            connections: 1,
            body_bytes: 0,
            output_bytes: 1,
        },
        IngressLimits {
            connections: 1,
            body_bytes: 1,
            output_bytes: 0,
        },
        IngressLimits {
            connections: usize::MAX,
            body_bytes: 2,
            output_bytes: 1,
        },
        IngressLimits {
            connections: usize::MAX,
            body_bytes: 1,
            output_bytes: 2,
        },
    ] {
        assert!(matches!(limits.validate(), Err(Error::Limit(_))));
    }
    for limits in [
        IngressLimits {
            connections: 65,
            ..Default::default()
        },
        IngressLimits {
            body_bytes: (1 << 20) + 1,
            ..Default::default()
        },
    ] {
        assert!(matches!(limits.validate(), Err(Error::Unsupported(_))));
    }
}

#[test]
fn bearer_configuration_refuses_empty_oversized_and_header_control_bytes() {
    let runtime = Runtime::builder().build().unwrap();
    for key in [
        String::new(),
        "a".repeat(1025),
        "secret\r\ninjected".into(),
        "not a bearer token".into(),
    ] {
        assert!(matches!(
            Server::builder(runtime.clone()).api_key(Some(key)).build(),
            Err(Error::InvalidInput(message))
                if message == "bearer token must be 1..=1024 visible ASCII bytes"
        ));
    }
    assert!(
        Server::builder(runtime)
            .api_key(Some("explicit-secret".into()))
            .build()
            .is_ok()
    );
}
