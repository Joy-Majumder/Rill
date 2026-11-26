//! Contiguous arrays for the NumPy-to-DLPack handoff.

use crate::graph::features::FeatureMatrix;
use crate::{Result, RillError};
use ndarray::{Array1, Array2};

pub fn assemble_feature_tensor(
    features: &FeatureMatrix,
    node_indices: &[u32],
) -> Result<Array2<f32>> {
    features.gather(node_indices)
}

pub fn assemble_edge_index(edges: &[[u32; 2]]) -> Result<Array2<i64>> {
    let values: Vec<i64> = edges
        .iter()
        .map(|edge| i64::from(edge[0]))
        .chain(edges.iter().map(|edge| i64::from(edge[1])))
        .collect();
    Array2::from_shape_vec((2, edges.len()), values)
        .map_err(|error| RillError::TensorAssembly(error.to_string()))
}

pub fn assemble_node_ids(nodes: &[u32]) -> Array1<i64> {
    Array1::from_iter(nodes.iter().map(|&node| i64::from(node)))
}

pub fn assemble_labels(labels: &[i64], width: usize, seeds: &[u32]) -> Result<Array2<i64>> {
    if width == 0 {
        return Err(RillError::TensorAssembly(
            "labels must contain complete rows".into(),
        ));
    }
    let rows = labels.chunks_exact(width);
    if !rows.remainder().is_empty() {
        return Err(RillError::TensorAssembly(
            "labels must contain complete rows".into(),
        ));
    }
    let num_nodes = labels.len() / width;
    if let Some(&node) = seeds.iter().find(|&&node| node as usize >= num_nodes) {
        return Err(RillError::TensorAssembly(format!(
            "label row index {node} is out of range"
        )));
    }

    let mut selected = Vec::with_capacity(seeds.len() * width);
    for &node in seeds {
        let start = node as usize * width;
        selected.extend_from_slice(&labels[start..start + width]);
    }
    Array2::from_shape_vec((seeds.len(), width), selected)
        .map_err(|error| RillError::TensorAssembly(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_index_has_pytorch_shape_and_order() {
        let edge_index = assemble_edge_index(&[[2, 0], [1, 0]]).unwrap();
        assert_eq!(edge_index.shape(), &[2, 2]);
        assert_eq!(edge_index.as_slice().unwrap(), &[2, 1, 0, 0]);
    }

    #[test]
    fn labels_are_gathered_for_seed_nodes_only() {
        let labels = assemble_labels(&[4, 5, 6, 7, 8, 9], 2, &[2, 0]).unwrap();
        assert_eq!(labels.as_slice().unwrap(), &[8, 9, 4, 5]);
    }
}
