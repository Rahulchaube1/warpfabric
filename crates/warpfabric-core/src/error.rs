use thiserror::Error;

/// Unified error type across all WarpFabric subsystems.
#[derive(Debug, Error)]
pub enum WarpError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid Safetensors format: {0}")]
    InvalidSafetensors(String),

    #[error("Tensor not found: {0}")]
    TensorNotFound(String),

    #[error("Out of memory: requested {requested} bytes, available {available} bytes")]
    OutOfMemory { requested: usize, available: usize },

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("Integrity check failed: expected {expected}, got {actual}")]
    IntegrityMismatch { expected: String, actual: String },

    #[error("Capacity exceeded: {0}")]
    CapacityExceeded(String),

    #[error("Stale policy version: sample version {sample_version} lags current {current_version} by more than max {max_lag}")]
    StalePolicy {
        sample_version: u64,
        current_version: u64,
        max_lag: u64,
    },
}

pub type Result<T> = std::result::Result<T, WarpError>;
