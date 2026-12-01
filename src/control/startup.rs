/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Report a fatal boot failure without starting the serving or goal loops.

use std::time::Duration;

use super::protocol::{HeartbeatVersion, NodeFailure, NodeStatus};
use crate::state::AppState;

pub(crate) async fn report_failure(
    state: &AppState,
    error: &str
) {
    state.set_draining(true);
    let Some(node) = state.mode.node() else {
        return;
    };
    let cache = state.cache_path.clone();
    let session = match tokio::task::spawn_blocking(move || super::session::next(&cache)).await {
        Ok(Ok(session)) => session,
        result => {
            tracing::error!(
                ?result,
                "cannot allocate session to report fatal startup error"
            );
            return;
        }
    };
    let mut status = NodeStatus::collect(state);
    status.fatal_error = Some(NodeFailure {
        code: "gpu_initialization_failed".into(),
        message: error.into(),
    });
    let url = format!(
        "{}/v1/nodes/{}/heartbeat",
        node.control_plane_url.trim_end_matches('/'),
        node.node_id
    );
    let token = std::env::var("MUNA_SERVER_TOKEN").ok();
    if let Err(error) = send_failure(&url, token.as_deref(), session, &mut status).await {
        tracing::error!(%error, "fatal startup report was not acknowledged; exiting anyway");
    }
}

async fn send_failure(
    url: &str,
    token: Option<&str>,
    session: u64,
    status: &mut NodeStatus,
) -> Result<(), String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .map_err(|error| error.to_string())?;
    // A short outage must not lose the reason for a bad boot. Bound retries:
    // an unreachable plane must not leave an unusable node running forever.
    for sequence in 1..=3 {
        status.heartbeat = HeartbeatVersion { session, sequence };
        let mut request = client.post(url).json(status);
        if let Some(token) = token {
            request = request.bearer_auth(token);
        }
        if super::reporting::send(request, status.heartbeat)
            .await
            .is_some_and(|reply| reply.drain)
        {
            tracing::info!("control plane acknowledged fatal startup error and drain");
            return Ok(());
        }
        if sequence < 3 {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }
    Err("Control plane did not acknowledge draining after three attempts".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        extract::State,
        http::{HeaderMap, StatusCode},
        routing::post,
        Json, Router,
    };
    use serde_json::{json, Value};
    use std::sync::{Arc, Mutex};

    struct Stub {
        reports: Mutex<Vec<Value>>,
        acknowledge: bool,
    }

    async fn receive(
        State(stub): State<Arc<Stub>>,
        headers: HeaderMap,
        Json(body): Json<Value>,
    ) -> (StatusCode, Json<Value>) {
        assert_eq!(headers["authorization"], "Bearer node-secret");
        let mut reports = stub.reports.lock().unwrap();
        reports.push(body.clone());
        let accepted = stub.acknowledge && reports.len() > 1;
        (
            if accepted {
                StatusCode::OK
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            },
            Json(json!({"session": body["session"], "sequence": body["sequence"], "drain": true})),
        )
    }

    async fn check(acknowledge: bool) {
        let stub = Arc::new(Stub {
            reports: Mutex::new(vec![]),
            acknowledge,
        });
        let app = Router::new()
            .route("/", post(receive))
            .with_state(stub.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let mut status = NodeStatus {
            heartbeat: Default::default(),
            node_id: Some("node".into()),
            version: "test".into(),
            uptime_s: 0,
            draining: true,
            fatal_error: Some(NodeFailure {
                code: "gpu_initialization_failed".into(),
                message: "CUDA error 35".into(),
            }),
            strict_lease_priority: false,
            disk_free_mb: None,
            disk_total_mb: None,
            compute_architecture: Some("sm_90".into()),
            gpus: vec![],
            models: vec![],
            load_events: None,
        };
        let result = send_failure(&url, Some("node-secret"), 42, &mut status).await;
        assert_eq!(result.is_ok(), acknowledge);
        let reports = stub.reports.lock().unwrap();
        assert_eq!(reports.len(), if acknowledge { 2 } else { 3 });
        for (i, body) in reports.iter().enumerate() {
            assert_eq!(body["session"], 42);
            assert_eq!(body["sequence"], i + 1);
            assert_eq!(body["draining"], true);
            assert_eq!(body["fatal_error"]["code"], "gpu_initialization_failed");
            assert!(body["models"].as_array().unwrap().is_empty());
        }
        server.abort();
    }

    #[tokio::test]
    async fn retries_fatal_report_until_plane_acknowledges_drain() {
        check(true).await;
    }

    #[tokio::test]
    async fn unavailable_plane_cannot_prevent_failed_node_from_exiting() {
        check(false).await;
    }
}
