//! Request-scoped hints from the original bounded native observation ring.
use super::{Handler, MAX_SUBSCRIPTION_RESOURCES, resources};
use crate::client::{
    ControlClient, MAX_OBSERVATION_PAGE,
    adapter::{Capabilities, Query, QueryResult},
};
use rmcp::{ErrorData, model::SubscriptionFilter, service::SubscriptionContext};
use std::{sync::atomic::Ordering, time::Duration};

const POLL_INTERVAL: Duration = Duration::from_millis(100);

pub(super) fn accepted(
    adapter: &ControlClient,
    capabilities: &Capabilities,
    requested: &SubscriptionFilter,
) -> SubscriptionFilter {
    let Some(uris) = requested.resource_subscriptions.as_ref() else {
        return SubscriptionFilter::new();
    };
    // rmcp's intersection preserves requested duplicates: bound the raw filter.
    if !adapter.grants().observe
        || uris.len() > MAX_SUBSCRIPTION_RESOURCES
        || !super::schema::query_supported("observations", capabilities)
    {
        return SubscriptionFilter::new();
    }
    let uri = resources::control_observations_uri(adapter.service_id());
    if uris.contains(&uri) {
        SubscriptionFilter::builder()
            .resource_subscription(uri)
            .build()
    } else {
        SubscriptionFilter::new()
    }
}

pub(super) async fn listen(
    handler: &Handler,
    context: SubscriptionContext,
) -> Result<(), ErrorData> {
    if context.accepted().resource_subscriptions.is_none() {
        return Ok(());
    }
    let _scope = tokio::select! {
        biased;
        _ = context.cancelled() => return Ok(()),
        _ = handler.state.wait_closed() => return Ok(()),
        scope = handler.state.listeners.read() => scope,
    };
    let Some(QueryResult::ObservationStart(mut cursor)) =
        query(handler, &context, Query::ObservationStart).await?
    else {
        return Ok(());
    };
    let uri = resources::control_observations_uri(handler.adapter.service_id());
    // The SDK acknowledged before listen: invalidate any snapshot from that gap.
    if !send(handler, &context, &uri).await {
        return Ok(());
    }
    loop {
        tokio::select! {
            biased;
            _ = context.cancelled() => return Ok(()),
            _ = handler.state.wait_closed() => return Ok(()),
            _ = tokio::time::sleep(POLL_INTERVAL) => {},
        }
        let Some(QueryResult::Observations(page)) = query(
            handler,
            &context,
            Query::Observations {
                cursor,
                limit: MAX_OBSERVATION_PAGE,
            },
        )
        .await?
        else {
            return Ok(());
        };
        cursor = page.next;
        if (page.missed != 0 || !page.events.is_empty()) && !send(handler, &context, &uri).await {
            return Ok(());
        }
    }
}

async fn query(
    handler: &Handler,
    context: &SubscriptionContext,
    query: Query,
) -> Result<Option<QueryResult>, ErrorData> {
    match handler
        .scoped_query(query, &context.request_context().ct)
        .await
    {
        Ok(result) => Ok(Some(result)),
        Err(error) if error.code.as_ref() == "mcp_closed" => Ok(None),
        Err(error) => Err(resources::error(error)),
    }
}

async fn send(handler: &Handler, context: &SubscriptionContext, uri: &str) -> bool {
    if handler.state.closed.load(Ordering::Acquire) || context.request_context().ct.is_cancelled() {
        return false;
    }
    tokio::select! {
        biased;
        _ = context.cancelled() => false,
        _ = handler.state.wait_closed() => false,
        result = context.sink().notify_resource_updated(uri) => result.is_ok(),
    }
}
