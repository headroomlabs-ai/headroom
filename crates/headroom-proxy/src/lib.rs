//! headroom-proxy library: transparent reverse proxy in front of the Python
//! Headroom proxy. Used by both `main.rs` and the integration tests.

#![forbid(unsafe_code)]

pub mod bedrock;
pub mod browser_origin;
pub mod cache_stabilization;
pub mod compression;
pub mod config;
pub mod error;
pub mod handlers;
pub mod headers;
pub mod health;
pub mod inbound_auth;
pub mod observability;
pub mod proxy;
pub mod responses_items;
pub mod sse;
pub mod tls;
pub mod upstream_path;
pub mod vertex;
pub mod websocket;

pub use config::Config;
pub use error::ProxyError;
pub use proxy::{build_app, AppState};
