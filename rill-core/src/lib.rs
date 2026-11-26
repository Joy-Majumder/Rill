//! Rill Core: Graph storage, parallel sampling, and zero-copy tensor export.

pub mod graph;
pub mod sampler;
pub mod tensor;

use thiserror::Error;

#[derive(Error, Debug)]
pub enum RillError {
    #[error("Graph construction failed: {0}")]
    GraphConstruction(String),
    #[error("Sampling failed: {0}")]
    Sampling(String),
    #[error("Tensor assembly failed: {0}")]
    TensorAssembly(String),
    #[error("DLPack export failed: {0}")]
    DlpackExport(String),
    #[error("Invalid argument: {0}")]
    InvalidArgument(String),
}

pub type Result<T> = std::result::Result<T, RillError>;
