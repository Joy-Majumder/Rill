//! Compressed graph storage and dense node features.

use crate::{Result, RillError};
use ndarray::Array2;
use rayon::prelude::*;
use std::sync::Arc;

const PARALLEL_GATHER_MIN_VALUES: usize = 65_536;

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

/// A graph with eagerly-built outgoing and incoming adjacency indexes.
#[derive(Debug, Clone)]
pub struct Graph {
    csr: Arc<CsrGraph>,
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
        if src.iter().chain(dst).any(|&node| node >= num_nodes) {
            return Err(RillError::GraphConstruction(
                "edge endpoint is outside the graph's node range".into(),
            ));
        }

        let num_edges = src.len() as u32;
        let mut out_degree = vec![0u32; num_nodes as usize];
        let mut in_degree = vec![0u32; num_nodes as usize];
        for (&source, &target) in src.iter().zip(dst) {
            out_degree[source as usize] += 1;
            in_degree[target as usize] += 1;
        }

        let out_indptr = prefix_sum(&out_degree);
        let in_indptr = prefix_sum(&in_degree);
        let mut out_indices = vec![0; num_edges as usize];
        let mut in_indices = vec![0; num_edges as usize];
        let mut out_attrs = edge_attr.map(|_| vec![0; num_edges as usize]);
        let mut in_attrs = edge_attr.map(|_| vec![0; num_edges as usize]);
        let mut out_positions = out_indptr[..num_nodes as usize].to_vec();
        let mut in_positions = in_indptr[..num_nodes as usize].to_vec();

        for (edge_index, (&source, &target)) in src.iter().zip(dst).enumerate() {
            let out_pos = out_positions[source as usize] as usize;
            out_indices[out_pos] = target;
            out_positions[source as usize] += 1;

            let in_pos = in_positions[target as usize] as usize;
            in_indices[in_pos] = source;
            in_positions[target as usize] += 1;

            if let Some(attrs) = edge_attr {
                out_attrs.as_mut().expect("attributes allocated")[out_pos] = attrs[edge_index];
                in_attrs.as_mut().expect("attributes allocated")[in_pos] = attrs[edge_index];
            }
        }

        Ok(Self {
            csr: Arc::new(CsrGraph {
                indptr: out_indptr,
                indices: out_indices,
                edge_attr: out_attrs,
                num_nodes,
                num_edges,
            }),
            csc: Arc::new(CscGraph {
                indptr: in_indptr,
                indices: in_indices,
                edge_attr: in_attrs,
                num_nodes,
                num_edges,
            }),
        })
    }

    /// Kept for compatibility; CSC is already built by `from_coo`.
    pub fn build_csc(&mut self) {}

    #[inline]
    pub fn neighbors_out(&self, node: u32) -> &[u32] {
        let start = self.csr.indptr[node as usize] as usize;
        let end = self.csr.indptr[node as usize + 1] as usize;
        &self.csr.indices[start..end]
    }

    #[inline]
    pub fn neighbors_in(&self, node: u32) -> &[u32] {
        let start = self.csc.indptr[node as usize] as usize;
        let end = self.csc.indptr[node as usize + 1] as usize;
        &self.csc.indices[start..end]
    }

    #[inline]
    pub fn edge_attr_out(&self, node: u32) -> Option<&[u32]> {
        self.csr.edge_attr.as_ref().map(|attr| {
            let start = self.csr.indptr[node as usize] as usize;
            let end = self.csr.indptr[node as usize + 1] as usize;
            &attr[start..end]
        })
    }

    #[inline]
    pub fn num_nodes(&self) -> u32 {
        self.csr.num_nodes
    }

    #[inline]
    pub fn num_edges(&self) -> u32 {
        self.csr.num_edges
    }

    pub fn csr(&self) -> &CsrGraph {
        &self.csr
    }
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

    #[derive(Debug, Clone)]
    pub struct FeatureMatrix {
        data: Array2<f32>,
    }

    impl FeatureMatrix {
        pub fn from_dense(data: Vec<f32>, num_nodes: u32, num_features: u32) -> Result<Self> {
            let shape = (num_nodes as usize, num_features as usize);
            let expected = shape.0.checked_mul(shape.1).ok_or_else(|| {
                RillError::InvalidArgument("feature matrix dimensions overflow".into())
            })?;
            if data.len() != expected {
                return Err(RillError::InvalidArgument(format!(
                    "expected {expected} feature values for shape ({}, {}), received {}",
                    shape.0,
                    shape.1,
                    data.len()
                )));
            }
            let data = Array2::from_shape_vec(shape, data)
                .map_err(|error| RillError::InvalidArgument(error.to_string()))?;
            Ok(Self { data })
        }

        pub fn gather(&self, indices: &[u32]) -> Result<Array2<f32>> {
            if let Some(&node) = indices
                .iter()
                .find(|&&node| node as usize >= self.data.nrows())
            {
                return Err(RillError::InvalidArgument(format!(
                    "feature row index {node} is out of range"
                )));
            }
            let num_features = self.data.ncols();
            let value_count = indices.len().checked_mul(num_features).ok_or_else(|| {
                RillError::InvalidArgument("gathered feature matrix dimensions overflow".into())
            })?;
            let source = self
                .data
                .as_slice()
                .expect("feature matrix is stored contiguously");
            let gathered = if num_features == 0 || indices.is_empty() {
                Vec::new()
            } else if value_count >= PARALLEL_GATHER_MIN_VALUES {
                let mut gathered = vec![0.0; value_count];
                gathered
                    .par_chunks_mut(num_features)
                    .zip(indices.par_iter())
                    .for_each(|(destination, &node)| {
                        let start = node as usize * num_features;
                        destination.copy_from_slice(&source[start..start + num_features]);
                    });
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
            self.data.nrows() as u32
        }

        #[inline]
        pub fn num_features(&self) -> u32 {
            self.data.ncols() as u32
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
        let gathered = features.gather(&[700, 0]).unwrap();
        assert_eq!(gathered.shape(), &[2, 128]);
        assert_eq!(gathered[[0, 0]], (700 * 128) as f32);
        assert_eq!(gathered[[0, 127]], (701 * 128 - 1) as f32);
        assert_eq!(gathered[[1, 0]], 0.0);
    }

    #[test]
    fn gathers_zero_width_features() {
        let features = FeatureMatrix::from_dense(vec![], 3, 0).unwrap();
        assert_eq!(features.gather(&[1, 2]).unwrap().shape(), &[2, 0]);
    }
}
