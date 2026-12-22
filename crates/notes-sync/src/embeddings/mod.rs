//! Semantic embeddings management for the MCP server.
//!
//! This module handles:
//! - Pluggable [`provider::EmbeddingProvider`] implementations (local ONNX via
//!   [`onnx::LocalOnnxProvider`], non-blocking local [`provider::CandleProvider`],
//!   or [`provider::DisabledProvider`])
//! - Loopback-only URL validation for optional local HTTP embedding endpoints
//! - Model downloading from Hugging Face at runtime (default)
//! - Model loading from embedded binary (with `embedded-model` feature)
//! - Provider lifecycle and query/document encoding via [`EmbeddingManager`]
//!
//! Vector persistence and legacy JSON cache archival are owned by SQLite
//! [`crate::index::store`].

#[cfg(not(feature = "embedded-model"))]
mod download;
mod manager;
pub mod models;
pub mod onnx;
pub mod provider;

pub use manager::EmbeddingManager;
