/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Exercise the production CDN client's inactivity timeout through downloads.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Response, StatusCode};
use futures_util::{stream, StreamExt};
use tokio::task::JoinHandle;

use super::*;

#[derive(Clone, Copy)]
enum Behavior {
    Progressing,
    StalledHeaders,
    StalledBody,
}

struct Fixture {
    root: PathBuf,
    url: String,
    attempts: Arc<AtomicUsize>,
    server: JoinHandle<()>,
}

impl Fixture {
    async fn new(behavior: Behavior) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "muna-download-timeout-{}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        let attempts = Arc::new(AtomicUsize::new(0));
        let app = axum::Router::new()
            .route("/resource", axum::routing::get(serve))
            .with_state((behavior, attempts.clone()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/resource", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self { root, url, attempts, server }
    }

    async fn download(&self) {
        let path = self.root.join("resource.bin");
        let bytes = Arc::new(AtomicUsize::new(0));
        let observed = bytes.clone();
        let progress: DownloadProgressFn = Arc::new(move |increment, _| {
            observed.fetch_add(increment as usize, Ordering::Relaxed);
        });
        let client = ServerClient::with_key(None);
        tokio::time::timeout(
            Duration::from_secs(16),
            Client::download(&client, &self.url, &path, Some(progress)),
        ).await.expect("download did not recover from the timeout").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), vec![7u8; 12]);
        assert_eq!(bytes.load(Ordering::Relaxed), 12, "retried bytes counted twice");
        assert_eq!(std::fs::read_dir(&self.root).unwrap().count(), 1);
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.abort();
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

async fn serve(
    State((behavior, attempts)): State<(Behavior, Arc<AtomicUsize>)>,
    headers: HeaderMap,
) -> Response<Body> {
    // Keep discovery immediate; the tests exercise the subsequent body range.
    if headers.get("range").unwrap() == "bytes=0-0" {
        return Response::builder()
            .status(StatusCode::PARTIAL_CONTENT)
            .header("content-range", "bytes 0-0/12")
            .header("content-length", "1")
            .body(Body::from(vec![7u8]))
            .unwrap();
    }
    assert_eq!(headers.get("range").unwrap(), "bytes=0-11");
    let first = attempts.fetch_add(1, Ordering::Relaxed) == 0;
    let body = match behavior {
        Behavior::Progressing => {
            // Twelve seconds overall, but never idle for more than one.
            Body::from_stream(stream::iter(0..12).then(|_| async {
                tokio::time::sleep(Duration::from_secs(1)).await;
                Ok::<_, std::io::Error>(vec![7u8])
            }))
        }
        Behavior::StalledHeaders if first => {
            tokio::time::sleep(Duration::from_secs(11)).await;
            Body::from(vec![7u8; 12])
        }
        Behavior::StalledBody if first => {
            // Deliver a prefix, then stop producing data until after expiry.
            Body::from_stream(stream::iter([1, 11]).then(|length| async move {
                if length == 11 {
                    tokio::time::sleep(Duration::from_secs(11)).await;
                }
                Ok::<_, std::io::Error>(vec![7u8; length])
            }))
        }
        _ => Body::from(vec![7u8; 12]),
    };
    Response::builder()
        .status(StatusCode::PARTIAL_CONTENT)
        .header("content-range", "bytes 0-11/12")
        .header("content-length", "12")
        .body(body)
        .unwrap()
}

#[tokio::test]
async fn progressing_ranges_can_exceed_ten_seconds() {
    let fixture = Fixture::new(Behavior::Progressing).await;
    fixture.download().await;
    assert_eq!(fixture.attempts.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn stalled_range_headers_are_retried() {
    let fixture = Fixture::new(Behavior::StalledHeaders).await;
    fixture.download().await;
    assert_eq!(fixture.attempts.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn stalled_range_bodies_are_retried_without_duplicate_progress() {
    let fixture = Fixture::new(Behavior::StalledBody).await;
    fixture.download().await;
    assert_eq!(fixture.attempts.load(Ordering::Relaxed), 2);
}
