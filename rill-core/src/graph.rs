//! Compressed graph storage and dense node features.

use crate::{Result, RillError};
use ndarray::Array2;
use rayon::prelude::*;
use std::sync::Arc;

const PARALLEL_GATHER_MIN_VALUES: usize = 65_536;
const GATHER_ROWS_PER_CHUNK: usize = 32;

/// CSR (Compressed Sparse Row) storage for outgoing edges.
#[derive(Debug, Clone)]
pub struct CsrGraph {
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    pub edge_attr: Option<Vec<u32>>,
    pub num_nodes: u32,
    pub num_edges: u32,
}

/// CSC (Compressed Sparse Column) storage for incoming edges.
#[derive(Debug, Clone)]
pub struct CscGraph {
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    pub edge_attr: Option<Vec<u32>>,
    pub num_nodes: u32,
    pub num_edges: u32,
}

/// A graph with incoming (CSC) and optional outgoing (CSR) adjacency indexes.
#[derive(Debug, Clone)]
pub struct Graph {
    csr: Option<Arc<CsrGraph>>,
    csc: Arc<CscGraph>,
}

impl Graph {
    /// Build CSR and CSC indexes from a COO edge list.
    pub fn from_coo(
        num_nodes: u32,
        src: &[u32],
        dst: &[u32],
        edge_attr: Option<&[u32]>,
    ) -> Result<Self> {
        validate_coo(num_nodes, src, dst, edge_attr)?;

        let num_edges = src.len() as u32;
        let ((out_indptr, out_indices, out_attrs), (in_indptr, in_indices, in_attrs)) = rayon::join(
            || build_compressed(num_nodes, src, dst, edge_attr),
            || build_compressed(num_nodes, dst, src, edge_attr),
        );

        Ok(Self {
            csr: Some(Arc::new(CsrGraph {
                indptr: out_indptr,
                indices: out_indices,
                edge_attr: out_attrs,
                num_nodes,
                num_edges,
            })),
            csc: Arc::new(CscGraph {
                indptr: in_indptr,
                indices: in_indices,
                edge_attr: in_attrs,
                num_nodes,
                num_edges,
            }),
        })
    }

    /// Build only the CSC (incoming) index from a COO edge list.
    pub fn from_coo_csc(
        num_nodes: u32,
        src: &[u32],
        dst: &[u32],
        edge_attr: Option<&[u32]>,
    ) -> Result<Self> {
        validate_coo(num_nodes, src, dst, edge_attr)?;

        let num_edges = src.len() as u32;
        let (in_indptr, in_indices, in_attrs) = build_compressed(num_nodes, dst, src, edge_attr);

        Ok(Self {
            csr: None,
            csc: Arc::new(CscGraph {
                indptr: in_indptr,
                indices: in_indices,
                edge_attr: in_attrs,
                num_nodes,
                num_edges,
            }),
        })
    }

    /// Kept for compatibility; CSC is already built by `from_coo` and `from_coo_csc`.
    pub fn build_csc(&mut self) {}

    #[inline]
    pub fn neighbors_out(&self, node: u32) -> &[u32] {
        let csr = self.csr();
        let start = csr.indptr[node as usize] as usize;
        let end = csr.indptr[node as usize + 1] as usize;
        &csr.indices[start..end]
    }

    #[inline]
    pub fn neighbors_in(&self, node: u32) -> &[u32] {
        let start = self.csc.indptr[node as usize] as usize;
        let end = self.csc.indptr[node as usize + 1] as usize;
        &self.csc.indices[start..end]
    }

    #[inline]
    pub fn neighbors_in_with_edges(&self, node: u32) -> (&[u32], Option<&[u32]>) {
        let start = self.csc.indptr[node as usize] as usize;
        let end = self.csc.indptr[node as usize + 1] as usize;
        let neighbors = &self.csc.indices[start..end];
        let edge_attr = self.csc.edge_attr.as_ref().map(|attr| &attr[start..end]);
        (neighbors, edge_attr)
    }

    #[inline]
    pub fn edge_attr_out(&self, node: u32) -> Option<&[u32]> {
        let csr = self.csr();
        csr.edge_attr.as_ref().map(|attr| {
            let start = csr.indptr[node as usize] as usize;
            let end = csr.indptr[node as usize + 1] as usize;
            &attr[start..end]
        })
    }

    #[inline]
    pub fn has_edge_attr(&self) -> bool {
        self.csc.edge_attr.is_some()
    }

    #[inline]
    pub fn num_nodes(&self) -> u32 {
        self.csc.num_nodes
    }

    #[inline]
    pub fn num_edges(&self) -> u32 {
        self.csc.num_edges
    }

    pub fn csr(&self) -> &CsrGraph {
        self.csr
            .as_deref()
            .expect("CSR index was not built for CSC-only graph")
    }
}

fn validate_coo(num_nodes: u32, src: &[u32], dst: &[u32], edge_attr: Option<&[u32]>) -> Result<()> {
    if src.len() != dst.len() {
        return Err(RillError::GraphConstruction(
            "src and dst must have the same length".into(),
        ));
    }
    if src.len() > u32::MAX as usize {
        return Err(RillError::GraphConstruction(
            "edge count exceeds the supported u32 range".into(),
        ));
    }
    if edge_attr.is_some_and(|attr| attr.len() != src.len()) {
        return Err(RillError::GraphConstruction(
            "edge_attr must have the same length as src and dst".into(),
        ));
    }
    if src
        .par_iter()
        .chain(dst.par_iter())
        .any(|&node| node >= num_nodes)
    {
        return Err(RillError::GraphConstruction(
            "edge endpoint is outside the graph's node range".into(),
        ));
    }
    Ok(())
}

fn build_compressed(
    num_nodes: u32,
    major: &[u32],
    minor: &[u32],
    edge_attr: Option<&[u32]>,
) -> (Vec<u32>, Vec<u32>, Option<Vec<u32>>) {
    let mut degrees = vec![0u32; num_nodes as usize];
    for &node in major {
        degrees[node as usize] += 1;
    }
    let indptr = prefix_sum(&degrees);
    let mut indices = vec![0; major.len()];
    let mut attrs = edge_attr.map(|_| vec![0; major.len()]);
    let mut positions = indptr[..num_nodes as usize].to_vec();

    for (edge_index, (&maj, &min)) in major.iter().zip(minor).enumerate() {
        let pos = positions[maj as usize] as usize;
        indices[pos] = min;
        positions[maj as usize] += 1;
        if let Some(attr) = edge_attr {
            attrs.as_mut().expect("attributes allocated")[pos] = attr[edge_index];
        }
    }
    (indptr, indices, attrs)
}

fn prefix_sum(degrees: &[u32]) -> Vec<u32> {
    let mut indptr = Vec::with_capacity(degrees.len() + 1);
    indptr.push(0);
    for &degree in degrees {
        indptr.push(indptr.last().copied().unwrap() + degree);
    }
    indptr
}

/// Dense row-major feature storage.
pub mod features {
    use super::*;

    #[derive(Clone)]
    enum FeatureStorage {
        Owned(Vec<f32>),
        Shared {
            _owner: Arc<dyn Send + Sync>,
            ptr: *const f32,
            len: usize,
        },
    }

    // SAFETY: `Shared` holds an `Arc<dyn Send + Sync>` keeping the immutable backing buffer alive
    // for the lifetime of `FeatureStorage`, and `FeatureMatrix` only exposes shared `&[f32]` reads.
    unsafe impl Send for FeatureStorage {}
    unsafe impl Sync for FeatureStorage {}

    impl std::fmt::Debug for FeatureStorage {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::Owned(vec) => f.debug_tuple("Owned").field(&vec.len()).finish(),
                Self::Shared { len, .. } => f.debug_struct("Shared").field("len", len).finish(),
            }
        }
    }

    #[derive(Debug, Clone)]
    pub struct FeatureMatrix {
        storage: FeatureStorage,
        num_nodes: u32,
        num_features: u32,
    }

    fn validate_feature_len(num_nodes: u32, num_features: u32, len: usize) -> Result<usize> {
        let expected = (num_nodes as usize)
            .checked_mul(num_features as usize)
            .ok_or_else(|| {
                RillError::InvalidArgument("feature matrix dimensions overflow".into())
            })?;
        if len != expected {
            return Err(RillError::InvalidArgument(format!(
                "expected {expected} feature values for shape ({num_nodes}, {num_features}), received {len}"
            )));
        }
        Ok(expected)
    }

    impl FeatureMatrix {
        pub fn from_dense(data: Vec<f32>, num_nodes: u32, num_features: u32) -> Result<Self> {
            validate_feature_len(num_nodes, num_features, data.len())?;
            Ok(Self {
                storage: FeatureStorage::Owned(data),
                num_nodes,
                num_features,
            })
        }

        /// Borrow a contiguous row-major `f32` buffer owned by an external runtime (e.g., PyTorch/NumPy).
        ///
        /// # Safety
        /// `ptr` must be non-null (when `len > 0`), properly aligned for `f32`, and point to `len`
        /// immutable, initialized `f32` elements that remain valid and unmutated as long as `owner` is alive.
        pub unsafe fn from_borrowed(
            owner: Arc<dyn Send + Sync>,
            ptr: *const f32,
            len: usize,
            num_nodes: u32,
            num_features: u32,
        ) -> Result<Self> {
            validate_feature_len(num_nodes, num_features, len)?;
            if len > 0 && ptr.is_null() {
                return Err(RillError::InvalidArgument(
                    "borrowed feature pointer cannot be null".into(),
                ));
            }
            Ok(Self {
                storage: FeatureStorage::Shared {
                    _owner: owner,
                    ptr,
                    len,
                },
                num_nodes,
                num_features,
            })
        }

        #[inline]
        fn as_slice(&self) -> &[f32] {
            match &self.storage {
                FeatureStorage::Owned(data) => data.as_slice(),
                FeatureStorage::Shared { ptr, len, .. } => {
                    if *len == 0 {
                        &[]
                    } else {
                        // SAFETY: Validated non-null, `len` elements kept alive by `_owner`.
                        unsafe { std::slice::from_raw_parts(*ptr, *len) }
                    }
                }
            }
        }

        pub fn gather(&self, indices: &[u32]) -> Result<Array2<f32>> {
            if let Some(&node) = indices.iter().find(|&&node| node >= self.num_nodes) {
                return Err(RillError::InvalidArgument(format!(
                    "feature row index {node} is out of range"
                )));
            }
            let num_features = self.num_features as usize;
            let value_count = indices.len().checked_mul(num_features).ok_or_else(|| {
                RillError::InvalidArgument("gathered feature matrix dimensions overflow".into())
            })?;
            let source = self.as_slice();
            let gathered = if num_features == 0 || indices.is_empty() {
                Vec::new()
            } else if value_count >= PARALLEL_GATHER_MIN_VALUES {
                let mut gathered = vec![0.0; value_count];
                let chunk_values = num_features.saturating_mul(GATHER_ROWS_PER_CHUNK);
                gathered.par_chunks_mut(chunk_values).enumerate().for_each(
                    |(chunk_index, destination)| {
                        let first_row = chunk_index * GATHER_ROWS_PER_CHUNK;
                        let row_count = destination.len() / num_features;
                        for (output_row, &node) in
                            indices[first_row..first_row + row_count].iter().enumerate()
                        {
                            let source_start = node as usize * num_features;
                            let output_start = output_row * num_features;
                            destination[output_start..output_start + num_features].copy_from_slice(
                                &source[source_start..source_start + num_features],
                            );
                        }
                    },
                );
                gathered
            } else {
                let mut gathered = Vec::with_capacity(value_count);
                for &node in indices {
                    let start = node as usize * num_features;
                    gathered.extend_from_slice(&source[start..start + num_features]);
                }
                gathered
            };
            Array2::from_shape_vec((indices.len(), num_features), gathered)
                .map_err(|error| RillError::InvalidArgument(error.to_string()))
        }

        #[inline]
        pub fn num_nodes(&self) -> u32 {
            self.num_nodes
        }

        #[inline]
        pub fn num_features(&self) -> u32 {
            self.num_features
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{features::FeatureMatrix, Graph};

    #[test]
    fn builds_outgoing_and_incoming_neighbors() {
        let graph = Graph::from_coo(4, &[0, 2, 1], &[1, 1, 3], None).unwrap();
        assert_eq!(graph.neighbors_out(0), &[1]);
        assert_eq!(graph.neighbors_in(1), &[0, 2]);
        assert_eq!(graph.neighbors_in(3), &[1]);
    }

    #[test]
    fn rejects_invalid_edges_and_feature_shapes() {
        assert!(Graph::from_coo(2, &[2], &[0], None).is_err());
        assert!(Graph::from_coo(2, &[0], &[1], Some(&[])).is_err());
        assert!(FeatureMatrix::from_dense(vec![1.0], 1, 2).is_err());
    }

    #[test]
    fn gathers_rows_in_requested_order() {
        let features = FeatureMatrix::from_dense(vec![1., 2., 3., 4., 5., 6.], 3, 2).unwrap();
        assert_eq!(
            features.gather(&[2, 0]).unwrap().as_slice().unwrap(),
            &[5., 6., 1., 2.]
        );
    }

    #[test]
    fn parallel_gather_preserves_requested_row_order() {
        let data = (0..1024 * 128).map(|value| value as f32).collect();
        let features = FeatureMatrix::from_dense(data, 1024, 128).unwrap();
        let indices: Vec<u32> = (0..513).rev().collect();
        let gathered = features.gather(&indices).unwrap();
        assert_eq!(gathered.shape(), &[513, 128]);
        assert_eq!(gathered[[0, 0]], (512 * 128) as f32);
        assert_eq!(gathered[[0, 127]], (513 * 128 - 1) as f32);
        assert_eq!(gathered[[512, 0]], 0.0);
    }

    #[test]
    fn builds_csc_only_without_csr() {
        let graph = Graph::from_coo_csc(4, &[0, 2, 1], &[1, 1, 3], None).unwrap();
        assert_eq!(graph.num_nodes(), 4);
        assert_eq!(graph.num_edges(), 3);
        assert_eq!(graph.neighbors_in(1), &[0, 2]);
        assert_eq!(graph.neighbors_in(3), &[1]);
    }

    #[test]
    fn gathers_zero_width_features() {
        let features = FeatureMatrix::from_dense(vec![], 3, 0).unwrap();
        assert_eq!(features.gather(&[1, 2]).unwrap().shape(), &[2, 0]);
    }
}
