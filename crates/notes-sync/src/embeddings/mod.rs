//! Semantic embeddings management for the MCP server.
//!
//! This module handles:
//! - Pluggable [`EmbeddingProvider`] implementations (defaulting to non-blocking
//!   local [`CandleProvider`])
//! - Loopback-only URL validation for optional local HTTP embedding endpoints
//! - Model downloading from Hugging Face at runtime (default)
//! - Model loading from embedded binary (with `embedded-model` feature)
//! - Embedding generation with dynamic-dimension caching
//! - Cache persistence to a versioned, atomically-replaced snapshot under
//!   `.obsidian/`, reused across processes when content, model identity, and
//!   vector dimension all match

#[cfg(not(feature = "embedded-model"))]
mod download;
mod manager;
pub mod models;
pub mod onnx;
mod persist;
pub mod provider;

pub use manager::EmbeddingManager;
