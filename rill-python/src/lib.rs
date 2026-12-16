//! Native graph sampling backend for the Python package.

// PyO3's generated wrappers trigger this false positive for PyResult methods.
#![allow(clippy::useless_conversion)]

use ndarray::Array1;
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyModule, PyTuple};
use rand::prelude::SliceRandom;
use rand::rngs::SmallRng;
use rand::Rng;
use rand::SeedableRng;
use rayon::prelude::*;
use rill_core::graph::features::FeatureMatrix;
use rill_core::{graph::Graph, sampler, tensor};
use std::collections::HashMap;
use std::sync::Arc;

struct Labels {
    values: Vec<i64>,
    width: usize,
    is_vector: bool,
}

struct FloatLabels {
    values: Vec<f32>,
    width: usize,
    is_vector: bool,
}

enum LinkLabels {
    Integer(Labels),
    Float(FloatLabels),
}

struct EdgeFeatures {
    matrix: FeatureMatrix,
    is_vector: bool,
}

struct HeteroNodeType {
    name: String,
    features: FeatureMatrix,
    labels: Option<Labels>,
    num_nodes: u32,
}

struct HeteroEdgeType {
    src: String,
    relation: String,
    dst: String,
    graph: Graph,
    edge_features: Option<EdgeFeatures>,
}

#[pyclass]
struct RillHeteroLoader {
    node_types: Vec<HeteroNodeType>,
    edge_types: Vec<HeteroEdgeType>,
    input_nodes: HashMap<String, Vec<u32>>,
    order: HashMap<String, Vec<u32>>,
    primary_node_type: String,
    num_neighbors: Vec<u32>,
    batch_size: usize,
    cursor: usize,
    shuffle: bool,
    replace: bool,
    seed: u64,
    epoch: u64,
}

#[pymethods]
impl RillHeteroLoader {
    #[new]
    #[pyo3(signature = (data, num_neighbors, batch_size=1024, shuffle=true, seed=42, input_nodes=None, replace=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        num_neighbors: &Bound<'_, PyAny>,
        batch_size: usize,
        shuffle: bool,
        seed: u64,
        input_nodes: Option<&Bound<'_, PyAny>>,
        replace: bool,
    ) -> PyResult<Self> {
        if batch_size == 0 {
            return Err(PyValueError::new_err(
                "batch_size must be greater than zero",
            ));
        }

        let node_names = if let Ok(names) = data.getattr("node_types") {
            names.extract::<Vec<String>>()?
        } else if let Ok(dict) = data.downcast::<PyDict>() {
            dict.get_item("node_types")?
                .ok_or_else(|| PyKeyError::new_err("node_types is required"))?
                .extract::<Vec<String>>()?
        } else {
            return Err(PyValueError::new_err(
                "heterogeneous data must provide node_types",
            ));
        };
        if node_names.is_empty() {
            return Err(PyValueError::new_err(
                "heterogeneous data must contain at least one node type",
            ));
        }

        let edge_names = if let Ok(names) = data.getattr("edge_types") {
            names.extract::<Vec<(String, String, String)>>()?
        } else if let Ok(dict) = data.downcast::<PyDict>() {
            dict.get_item("edge_types")?
                .ok_or_else(|| PyKeyError::new_err("edge_types is required"))?
                .extract::<Vec<(String, String, String)>>()?
        } else {
            Vec::new()
        };

        let x_dict = hetero_dict(py, data, "x_dict")?;
        let y_dict = hetero_dict(py, data, "y_dict").unwrap_or_else(|_| PyDict::new_bound(py));
        let edge_index_dict = hetero_dict(py, data, "edge_index_dict")?;
        let edge_attr_dict = hetero_dict_optional(py, data, "edge_attr_dict")?;

        let mut node_types = Vec::with_capacity(node_names.len());
        for name in &node_names {
            let features_obj = x_dict.get_item(name.as_str())?.ok_or_else(|| {
                PyKeyError::new_err(format!("x_dict is missing node type {name}"))
            })?;
            let feature_shape = array_shape(py, &features_obj)?;
            if feature_shape.len() != 2 {
                return Err(PyValueError::new_err(format!(
                    "x for node type {name} must have shape (num_nodes, num_features)"
                )));
            }
            let num_nodes = u32::try_from(feature_shape[0]).map_err(|_| {
                PyValueError::new_err(format!("node type {name} has too many nodes"))
            })?;
            let num_features = u32::try_from(feature_shape[1]).map_err(|_| {
                PyValueError::new_err(format!("node type {name} has too many features"))
            })?;
            let features = borrowed_feature_matrix(py, &features_obj, num_nodes, num_features)?;

            let labels = y_dict
                .get_item(name.as_str())?
                .map(|value| {
                    let shape = array_shape(py, &value)?;
                    if !(shape.len() == 1 || shape.len() == 2) || shape[0] != num_nodes as usize {
                        return Err(PyValueError::new_err(format!(
                            "y for node type {name} must have shape (num_nodes,) or (num_nodes, num_targets)"
                        )));
                    }
                    let width = shape.get(1).copied().unwrap_or(1);
                    let values = array_i64(py, &value)?;
                    if values.len() != num_nodes as usize * width {
                        return Err(PyValueError::new_err(format!("y for node type {name} has an invalid shape")));
                    }
                    Ok(Labels {
                        values,
                        width,
                        is_vector: shape.len() == 1,
                    })
                })
                .transpose()?;

            node_types.push(HeteroNodeType {
                name: name.clone(),
                features,
                labels,
                num_nodes,
            });
        }

        let mut edge_types = Vec::with_capacity(edge_names.len());
        for (src, relation, dst) in edge_names {
            let edge_index = edge_index_dict
                .get_item((src.as_str(), relation.as_str(), dst.as_str()))?
                .ok_or_else(|| {
                    PyKeyError::new_err(format!(
                        "edge_index_dict is missing ({src}, {relation}, {dst})"
                    ))
                })?;
            let edge_shape = array_shape(py, &edge_index)?;
            if edge_shape.len() != 2 || edge_shape[0] != 2 {
                return Err(PyValueError::new_err(format!(
                    "edge_index for ({src}, {relation}, {dst}) must have shape (2, num_edges)"
                )));
            }
            let src_count = node_types
                .iter()
                .find(|node| node.name == src)
                .ok_or_else(|| PyValueError::new_err(format!("unknown source node type {src}")))?
                .num_nodes;
            let dst_count = node_types
                .iter()
                .find(|node| node.name == dst)
                .ok_or_else(|| {
                    PyValueError::new_err(format!("unknown destination node type {dst}"))
                })?
                .num_nodes;
            let num_relation_nodes = src_count.max(dst_count);
            let edge_values = array_u32(py, &edge_index)?;
            if edge_values.len() != 2 * edge_shape[1] {
                return Err(PyValueError::new_err(
                    "heterogeneous edge_index has an invalid shape",
                ));
            }
            let num_edges = u32::try_from(edge_shape[1])
                .map_err(|_| PyValueError::new_err("heterogeneous edge type has too many edges"))?;
            let edge_ids: Vec<u32> = (0..num_edges).collect();
            let graph = Graph::from_coo_csc(
                num_relation_nodes,
                &edge_values[..edge_shape[1]],
                &edge_values[edge_shape[1]..],
                Some(&edge_ids),
            )
            .map_err(|error| PyValueError::new_err(error.to_string()))?;

            let edge_features = if let Some(attr_dict) = edge_attr_dict.as_ref() {
                attr_dict
                    .get_item((src.as_str(), relation.as_str(), dst.as_str()))?
                    .map(|value| {
                        let shape = array_shape(py, &value)?;
                        if !(shape.len() == 1 || shape.len() == 2) || shape[0] != edge_shape[1] {
                            return Err(PyValueError::new_err(format!(
                                "edge_attr for ({src}, {relation}, {dst}) must have shape (num_edges,) or (num_edges, num_edge_features)"
                            )));
                        }
                        let width = shape.get(1).copied().unwrap_or(1);
                        let matrix = borrowed_feature_matrix(
                            py,
                            &value,
                            num_edges,
                            u32::try_from(width).map_err(|_| {
                                PyValueError::new_err("edge_attr has too many columns")
                            })?,
                        )?;
                        Ok(EdgeFeatures {
                            matrix,
                            is_vector: shape.len() == 1,
                        })
                    })
                    .transpose()?
            } else {
                None
            };

            edge_types.push(HeteroEdgeType {
                src,
                relation,
                dst,
                graph,
                edge_features,
            });
        }

        let fanout = parse_hetero_fanout(py, num_neighbors)?;
        if fanout.is_empty() {
            return Err(PyValueError::new_err(
                "num_neighbors must contain at least one hop",
            ));
        }

        let mut selected_input_nodes = HashMap::new();
        if let Some(nodes) = input_nodes {
            if let Ok(dict) = nodes.downcast::<PyDict>() {
                for (key, value) in dict.iter() {
                    let name = key.extract::<String>()?;
                    let node = node_types
                        .iter()
                        .find(|node| node.name == name)
                        .ok_or_else(|| {
                            PyValueError::new_err(format!("unknown input node type {name}"))
                        })?;
                    let selected = array_input_nodes(py, &value, node.num_nodes as usize)?;
                    selected_input_nodes.insert(name, selected);
                }
            } else if let Ok(tuple) = nodes.downcast::<PyTuple>() {
                if tuple.len() != 2 {
                    return Err(PyValueError::new_err(
                        "tuple input_nodes must be (node_type, node_ids)",
                    ));
                }
                let name = tuple.get_item(0)?.extract::<String>()?;
                let value = tuple.get_item(1)?;
                let node = node_types
                    .iter()
                    .find(|node| node.name == name)
                    .ok_or_else(|| {
                        PyValueError::new_err(format!("unknown input node type {name}"))
                    })?;
                let selected = array_input_nodes(py, &value, node.num_nodes as usize)?;
                selected_input_nodes.insert(name, selected);
            } else {
                return Err(PyValueError::new_err(
                    "heterogeneous input_nodes must be a dict or (node_type, node_ids)",
                ));
            }
        } else {
            let first = &node_types[0];
            selected_input_nodes.insert(first.name.clone(), (0..first.num_nodes).collect());
        }
        if selected_input_nodes.is_empty() {
            return Err(PyValueError::new_err(
                "input_nodes must select at least one node type",
            ));
        }
        let primary_node_type = selected_input_nodes.keys().next().cloned().unwrap();
        let mut seen = std::collections::HashSet::new();
        if let Some(nodes) = selected_input_nodes.get_mut(&primary_node_type) {
            nodes.retain(|node| seen.insert(*node));
            if let Some(&node) = nodes.iter().find(|&&node| {
                node_types
                    .iter()
                    .find(|item| item.name == primary_node_type)
                    .is_some_and(|item| node >= item.num_nodes)
            }) {
                return Err(PyValueError::new_err(format!(
                    "input node {node} is outside node type {primary_node_type}"
                )));
            }
        }

        let order = selected_input_nodes.clone();
        Ok(Self {
            node_types,
            edge_types,
            input_nodes: selected_input_nodes,
            order,
            primary_node_type,
            num_neighbors: fanout,
            batch_size,
            cursor: 0,
            shuffle,
            replace,
            seed,
            epoch: 0,
        })
    }

    fn __len__(&self) -> usize {
        self.input_nodes
            .get(&self.primary_node_type)
            .map_or(0, |nodes| nodes.len().div_ceil(self.batch_size))
    }

    fn reset(&mut self) {
        self.order = self.input_nodes.clone();
        self.cursor = 0;
        if self.shuffle {
            let mut rng = SmallRng::seed_from_u64(self.seed.wrapping_add(self.epoch));
            if let Some(nodes) = self.order.get_mut(&self.primary_node_type) {
                nodes.shuffle(&mut rng);
            }
        }
        self.epoch = self.epoch.wrapping_add(1);
    }

    fn next_batch(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let primary_nodes = self
            .order
            .get(&self.primary_node_type)
            .cloned()
            .unwrap_or_default();
        if self.cursor >= primary_nodes.len() {
            return Ok(None);
        }
        let end = self
            .cursor
            .saturating_add(self.batch_size)
            .min(primary_nodes.len());
        let seeds = primary_nodes[self.cursor..end].to_vec();
        self.cursor = end;

        let computed = py
            .allow_threads(|| -> rill_core::Result<_> {
                sample_heterogeneous_batch(
                    &self.edge_types,
                    &self.primary_node_type,
                    &seeds,
                    &self.num_neighbors,
                    self.seed.wrapping_add(self.epoch),
                    self.replace,
                )
            })
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;

        let batch = PyDict::new_bound(py);
        let x_dict = PyDict::new_bound(py);
        let n_id_dict = PyDict::new_bound(py);
        let edge_index_dict = PyDict::new_bound(py);
        let y_dict = PyDict::new_bound(py);
        let edge_attr_dict = PyDict::new_bound(py);

        for (node_type, node_ids) in &computed.nodes {
            let node = self
                .node_types
                .iter()
                .find(|item| item.name == *node_type)
                .unwrap();
            let features = tensor::assemble_feature_tensor(&node.features, node_ids)
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            x_dict.set_item(node_type, features.into_pyarray_bound(py))?;
            n_id_dict.set_item(
                node_type,
                tensor::assemble_node_ids(node_ids).into_pyarray_bound(py),
            )?;
            if let Some(labels) = &node.labels {
                if node_type == &self.primary_node_type {
                    let seed_nodes: Vec<u32> =
                        node_ids[..computed.batch_size.min(node_ids.len())].to_vec();
                    let selected =
                        tensor::assemble_labels(&labels.values, labels.width, &seed_nodes)
                            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                    if labels.is_vector {
                        y_dict.set_item(
                            node_type,
                            Array1::from_iter(selected.column(0).iter().copied())
                                .into_pyarray_bound(py),
                        )?;
                    } else {
                        y_dict.set_item(node_type, selected.into_pyarray_bound(py))?;
                    }
                }
            }
        }

        for (edge_type, edges) in &computed.edges {
            if edges.is_empty() {
                continue;
            }
            let edge_index = tensor::assemble_edge_index(edges)
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            edge_index_dict.set_item(
                (
                    edge_type.0.as_str(),
                    edge_type.1.as_str(),
                    edge_type.2.as_str(),
                ),
                edge_index.into_pyarray_bound(py),
            )?;
        }
        for (edge_type, edge_ids, edge_features, is_vector) in &computed.edge_attrs {
            let values = tensor::assemble_feature_tensor(edge_features, edge_ids)
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            let output = if *is_vector {
                Array1::from_iter(values.column(0).iter().copied())
                    .into_pyarray_bound(py)
                    .into_any()
                    .unbind()
            } else {
                values.into_pyarray_bound(py).into_any().unbind()
            };
            edge_attr_dict.set_item(
                (
                    edge_type.0.as_str(),
                    edge_type.1.as_str(),
                    edge_type.2.as_str(),
                ),
                output,
            )?;
        }

        batch.set_item("x_dict", x_dict)?;
        batch.set_item("n_id_dict", n_id_dict)?;
        batch.set_item("edge_index_dict", edge_index_dict)?;
        batch.set_item("batch_size", computed.batch_size)?;
        if y_dict.len() > 0 {
            batch.set_item("y_dict", y_dict)?;
        }
        if edge_attr_dict.len() > 0 {
            batch.set_item("edge_attr_dict", edge_attr_dict)?;
        }
        Ok(Some(batch.unbind()))
    }
}

type EdgeTypeKey = (String, String, String);
type HeteroEdges = Vec<(EdgeTypeKey, Vec<[u32; 2]>)>;
type HeteroEdgeAttrs = Vec<(EdgeTypeKey, Vec<u32>, FeatureMatrix, bool)>;

struct HeteroBatchOutput {
    nodes: HashMap<String, Vec<u32>>,
    edges: HeteroEdges,
    edge_attrs: HeteroEdgeAttrs,
    batch_size: usize,
}

fn hetero_dict<'py>(
    _py: Python<'py>,
    data: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyDict>> {
    if let Ok(dict) = data.downcast::<PyDict>() {
        let value = dict
            .get_item(name)?
            .ok_or_else(|| PyKeyError::new_err(format!("{name} is required")))?;
        value
            .downcast_into::<PyDict>()
            .map_err(|error| PyValueError::new_err(error.to_string()))
    } else {
        let value = data.getattr(name)?;
        value
            .downcast::<PyDict>()
            .cloned()
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

fn hetero_dict_optional<'py>(
    _py: Python<'py>,
    data: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    if let Ok(dict) = data.downcast::<PyDict>() {
        if let Some(value) = dict.get_item(name)? {
            return value
                .downcast::<PyDict>()
                .map(|dict| Some(dict.clone()))
                .map_err(|error| PyValueError::new_err(error.to_string()));
        }
        return Ok(None);
    }
    if data.hasattr(name)? {
        let value = data.getattr(name)?;
        if value.is_none() {
            return Ok(None);
        }
        return value
            .downcast::<PyDict>()
            .map(|dict| Some(dict.clone()))
            .map_err(|error| PyValueError::new_err(error.to_string()));
    }
    Ok(None)
}

fn parse_hetero_fanout(_py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    let fanout: Vec<i64> = value.extract().map_err(|_| {
        PyValueError::new_err(
            "heterogeneous num_neighbors must be a list of fanouts; dictionary fanouts are not implemented yet",
        )
    })?;
    if fanout.is_empty() {
        return Ok(Vec::new());
    }
    let fanout = fanout
        .into_iter()
        .map(|entry| {
            if entry == -1 {
                Ok(u32::MAX)
            } else {
                u32::try_from(entry).map_err(|_| {
                    PyValueError::new_err(
                        "num_neighbors entries must be -1 (all) or non-negative u32 integers",
                    )
                })
            }
        })
        .collect::<PyResult<_>>()?;
    Ok(fanout)
}

fn hetero_node_seed(seed: u64, hop: u64, position: u64, node: u32) -> u64 {
    seed.wrapping_add(hop.wrapping_mul(0x9E3779B97F4A7C15))
        .wrapping_add(position.wrapping_mul(0xBF58476D1CE4E5B9))
        .wrapping_add(u64::from(node).wrapping_mul(0x94D049BB133111EB))
}

fn choose_hetero_neighbors(
    neighbors: &[u32],
    fanout: u32,
    replace: bool,
    seed: u64,
) -> Vec<(u32, usize)> {
    if fanout == u32::MAX {
        return neighbors
            .iter()
            .copied()
            .enumerate()
            .map(|(i, node)| (node, i))
            .collect();
    }
    let limit = fanout as usize;
    if limit == 0 {
        return Vec::new();
    }
    if !replace && neighbors.len() <= limit {
        return neighbors
            .iter()
            .copied()
            .enumerate()
            .map(|(i, node)| (node, i))
            .collect();
    }
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut selected = Vec::with_capacity(limit);
    if replace {
        for _ in 0..limit {
            let offset = rng.gen_range(0..neighbors.len());
            selected.push((neighbors[offset], offset));
        }
    } else {
        let mut offsets = (0..neighbors.len()).collect::<Vec<_>>();
        offsets.shuffle(&mut rng);
        offsets.truncate(limit);
        selected.extend(
            offsets
                .into_iter()
                .map(|offset| (neighbors[offset], offset)),
        );
    }
    selected
}

fn sample_heterogeneous_batch(
    edge_types: &[HeteroEdgeType],
    primary_node_type: &str,
    seeds: &[u32],
    num_neighbors: &[u32],
    seed: u64,
    replace: bool,
) -> rill_core::Result<HeteroBatchOutput> {
    let mut nodes: HashMap<String, Vec<u32>> = HashMap::new();
    let mut local: HashMap<String, HashMap<u32, u32>> = HashMap::new();
    let mut frontier: HashMap<String, Vec<u32>> = HashMap::new();

    let mut primary_nodes = Vec::with_capacity(seeds.len());
    let mut primary_local = HashMap::new();
    for &node in seeds {
        if let std::collections::hash_map::Entry::Vacant(entry) = primary_local.entry(node) {
            let local_id = primary_nodes.len() as u32;
            entry.insert(local_id);
            primary_nodes.push(node);
        }
    }
    nodes.insert(primary_node_type.to_string(), primary_nodes);
    local.insert(primary_node_type.to_string(), primary_local);
    frontier.insert(primary_node_type.to_string(), seeds.to_vec());

    let mut edges: HeteroEdges = Vec::new();
    let mut edge_attrs: HeteroEdgeAttrs = Vec::new();

    for (hop, &fanout) in num_neighbors.iter().enumerate() {
        let mut next_frontier: HashMap<String, Vec<u32>> = HashMap::new();
        let mut next_frontier_seen: HashMap<String, std::collections::HashSet<u32>> =
            HashMap::new();
        for relation in edge_types {
            let targets = match frontier.get(&relation.dst) {
                Some(targets) => targets,
                None => continue,
            };
            let mut relation_edges = Vec::new();
            let mut relation_edge_ids = Vec::new();
            for (position, &target) in targets.iter().enumerate() {
                let target_local = match local.get(&relation.dst).and_then(|map| map.get(&target)) {
                    Some(&value) => value,
                    None => continue,
                };
                let (neighbors, edge_ids) = relation.graph.neighbors_in_with_edges(target);
                let selected = choose_hetero_neighbors(
                    neighbors,
                    fanout,
                    replace,
                    hetero_node_seed(seed, hop as u64, position as u64, target),
                );

                for (source, offset) in selected {
                    let src_map = local.entry(relation.src.clone()).or_default();
                    let source_local = if let Some(&value) = src_map.get(&source) {
                        value
                    } else {
                        let value = nodes.entry(relation.src.clone()).or_default().len() as u32;
                        nodes
                            .get_mut(&relation.src)
                            .expect("source node list created")
                            .push(source);
                        src_map.insert(source, value);
                        value
                    };
                    if next_frontier_seen
                        .entry(relation.src.clone())
                        .or_default()
                        .insert(source)
                    {
                        next_frontier
                            .entry(relation.src.clone())
                            .or_default()
                            .push(source);
                    }
                    relation_edges.push([source_local, target_local]);
                    if let Some(ids) = edge_ids {
                        relation_edge_ids.push(ids[offset]);
                    }
                }
            }

            if !relation_edges.is_empty() {
                let key = (
                    relation.src.clone(),
                    relation.relation.clone(),
                    relation.dst.clone(),
                );
                edges.push((key.clone(), relation_edges));
                if let Some(edge_features) = &relation.edge_features {
                    edge_attrs.push((
                        key,
                        relation_edge_ids,
                        edge_features.matrix.clone(),
                        edge_features.is_vector,
                    ));
                }
            }
        }
        frontier = next_frontier;
    }

    Ok(HeteroBatchOutput {
        nodes,
        edges,
        edge_attrs,
        batch_size: seeds.len(),
    })
}

#[pyclass]
struct RillLoader {
    graph: Graph,
    features: FeatureMatrix,
    edge_features: Option<EdgeFeatures>,
    labels: Option<Labels>,
    link_edges: Option<Vec<[u32; 2]>>,
    link_labels: Option<LinkLabels>,
    input_nodes: Vec<u32>,
    order: Vec<u32>,
    link_order: Vec<usize>,
    num_neighbors: Vec<u32>,
    batch_size: usize,
    cursor: usize,
    shuffle: bool,
    replace: bool,
    seed: u64,
    epoch: u64,
}

#[pymethods]
impl RillLoader {
    #[new]
    #[pyo3(signature = (data, num_neighbors, batch_size=1024, shuffle=true, seed=42, input_nodes=None, replace=false, edge_label_index=None, edge_label=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        num_neighbors: Vec<i64>,
        batch_size: usize,
        shuffle: bool,
        seed: u64,
        input_nodes: Option<&Bound<'_, PyAny>>,
        replace: bool,
        edge_label_index: Option<&Bound<'_, PyAny>>,
        edge_label: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if num_neighbors.is_empty() {
            return Err(PyValueError::new_err(
                "num_neighbors must contain at least one hop",
            ));
        }
        let num_neighbors: Vec<u32> = num_neighbors
            .into_iter()
            .map(|fanout| {
                if fanout == -1 {
                    Ok(u32::MAX)
                } else {
                    u32::try_from(fanout).map_err(|_| {
                        PyValueError::new_err(
                            "num_neighbors entries must be -1 (all) or non-negative u32 integers",
                        )
                    })
                }
            })
            .collect::<PyResult<_>>()?;
        if batch_size == 0 {
            return Err(PyValueError::new_err(
                "batch_size must be greater than zero",
            ));
        }

        let edge_index = get_value(data, "edge_index")?;
        let features_obj = get_value(data, "x")?;
        let edge_shape = array_shape(py, &edge_index)?;
        if edge_shape.len() != 2 || edge_shape[0] != 2 {
            return Err(PyValueError::new_err(
                "edge_index must have shape (2, num_edges)",
            ));
        }
        let feature_shape = array_shape(py, &features_obj)?;
        if feature_shape.len() != 2 {
            return Err(PyValueError::new_err(
                "x must have shape (num_nodes, num_features)",
            ));
        }
        let num_nodes = u32::try_from(feature_shape[0])
            .map_err(|_| PyValueError::new_err("x has too many rows"))?;

        let edge_values = array_u32(py, &edge_index)?;
        if edge_values.len() != edge_shape[0] * edge_shape[1] {
            return Err(PyValueError::new_err("edge_index has an invalid shape"));
        }
        let link_edges = edge_label_index
            .map(|value| {
                let shape = array_shape(py, value)?;
                if shape.len() != 2 || shape[0] != 2 {
                    return Err(PyValueError::new_err(
                        "edge_label_index must have shape (2, num_links)",
                    ));
                }
                let values = array_u32(py, value)?;
                if values.len() != shape[0] * shape[1] {
                    return Err(PyValueError::new_err(
                        "edge_label_index has an invalid shape",
                    ));
                }
                let links: Vec<[u32; 2]> = (0..shape[1])
                    .map(|index| [values[index], values[shape[1] + index]])
                    .collect();
                if let Some(&node) = links.iter().flatten().find(|&&node| node >= num_nodes) {
                    return Err(PyValueError::new_err(format!(
                        "edge_label_index node {node} is outside the graph's node range"
                    )));
                }
                Ok(links)
            })
            .transpose()?;
        if edge_label.is_some() && link_edges.is_none() {
            return Err(PyValueError::new_err(
                "edge_label requires edge_label_index",
            ));
        }
        let link_labels = edge_label
            .zip(link_edges.as_ref())
            .map(|(value, links)| parse_link_labels(py, value, links.len()))
            .transpose()?;

        let num_edges = edge_shape[1];
        let edge_features = optional_value(data, "edge_attr")?
            .map(|value| {
                let shape = array_shape(py, &value)?;
                if !(shape.len() == 1 || shape.len() == 2) || shape[0] != num_edges {
                    return Err(PyValueError::new_err(
                        "edge_attr must have shape (num_edges,) or (num_edges, num_edge_features)",
                    ));
                }
                let width = shape.get(1).copied().unwrap_or(1);
                if width == 0 {
                    return Err(PyValueError::new_err(
                        "edge_attr must contain at least one feature",
                    ));
                }
                let edge_count = u32::try_from(num_edges)
                    .map_err(|_| PyValueError::new_err("edge_attr has too many rows"))?;
                let col_count = u32::try_from(width)
                    .map_err(|_| PyValueError::new_err("edge_attr has too many columns"))?;
                let matrix = borrowed_feature_matrix(py, &value, edge_count, col_count)?;
                Ok(EdgeFeatures {
                    matrix,
                    is_vector: shape.len() == 1,
                })
            })
            .transpose()?;

        let edge_ids: Option<Vec<u32>> = if edge_features.is_some() {
            let edge_count = u32::try_from(num_edges)
                .map_err(|_| PyValueError::new_err("edge_index has too many edges"))?;
            Some((0..edge_count).collect())
        } else {
            None
        };
        let graph = Graph::from_coo_csc(
            num_nodes,
            &edge_values[..num_edges],
            &edge_values[num_edges..],
            edge_ids.as_deref(),
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        drop(edge_values);

        let num_feature_cols = u32::try_from(feature_shape[1])
            .map_err(|_| PyValueError::new_err("x has too many columns"))?;
        let features = borrowed_feature_matrix(py, &features_obj, num_nodes, num_feature_cols)?;

        let labels = optional_value(data, "y")?
            .map(|value| {
                let shape = array_shape(py, &value)?;
                if !(shape.len() == 1 || shape.len() == 2) || shape[0] != num_nodes as usize {
                    return Err(PyValueError::new_err(
                        "y must have shape (num_nodes,) or (num_nodes, num_targets)",
                    ));
                }
                let width = shape.get(1).copied().unwrap_or(1);
                if width == 0 {
                    return Err(PyValueError::new_err("y must contain at least one target"));
                }
                let values = array_i64(py, &value)?;
                if values.len() != num_nodes as usize * width {
                    return Err(PyValueError::new_err("y has an invalid shape"));
                }
                Ok(Labels {
                    values,
                    width,
                    is_vector: shape.len() == 1,
                })
            })
            .transpose()?;

        if link_edges.is_some() && input_nodes.is_some() {
            return Err(PyValueError::new_err(
                "input_nodes cannot be combined with edge_label_index",
            ));
        }
        let requested_nodes = if link_edges.is_some() {
            Vec::new()
        } else if let Some(nodes) = input_nodes {
            array_input_nodes(py, nodes, num_nodes as usize)?
        } else {
            (0..num_nodes).collect()
        };
        let mut seen = std::collections::HashSet::with_capacity(requested_nodes.len());
        let input_nodes: Vec<u32> = requested_nodes
            .into_iter()
            .filter(|node| seen.insert(*node))
            .collect();
        if let Some(&node) = input_nodes.iter().find(|&&node| node >= num_nodes) {
            return Err(PyValueError::new_err(format!(
                "input node {node} is outside the graph's node range"
            )));
        }

        Ok(Self {
            graph,
            features,
            edge_features,
            labels,
            link_order: link_edges
                .as_ref()
                .map_or_else(Vec::new, |links| (0..links.len()).collect()),
            link_edges,
            link_labels,
            input_nodes: input_nodes.clone(),
            order: input_nodes,
            num_neighbors,
            batch_size,
            cursor: 0,
            shuffle,
            replace,
            seed,
            epoch: 0,
        })
    }

    fn __len__(&self) -> usize {
        self.link_edges.as_ref().map_or_else(
            || self.input_nodes.len().div_ceil(self.batch_size),
            |links| links.len().div_ceil(self.batch_size),
        )
    }

    fn reset(&mut self) {
        self.order.clone_from(&self.input_nodes);
        self.link_order = self
            .link_edges
            .as_ref()
            .map_or_else(Vec::new, |links| (0..links.len()).collect());
        self.cursor = 0;
        if self.shuffle {
            let mut rng = SmallRng::seed_from_u64(self.seed.wrapping_add(self.epoch));
            if self.link_edges.is_some() {
                self.link_order.shuffle(&mut rng);
            } else {
                self.order.shuffle(&mut rng);
            }
        }
        self.epoch = self.epoch.wrapping_add(1);
    }

    fn next_batch(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let (seeds, selected_links, selected_link_ids) = if let Some(link_edges) = &self.link_edges
        {
            if self.cursor >= self.link_order.len() {
                return Ok(None);
            }
            let end = self
                .cursor
                .saturating_add(self.batch_size)
                .min(self.link_order.len());
            let link_ids = self.link_order[self.cursor..end].to_vec();
            self.cursor = end;
            let links: Vec<[u32; 2]> = link_ids.iter().map(|&index| link_edges[index]).collect();
            let mut seen = std::collections::HashSet::with_capacity(links.len() * 2);
            let seeds = links
                .iter()
                .flatten()
                .copied()
                .filter(|node| seen.insert(*node))
                .collect();
            (seeds, Some(links), Some(link_ids))
        } else {
            if self.cursor >= self.order.len() {
                return Ok(None);
            }
            let end = self
                .cursor
                .saturating_add(self.batch_size)
                .min(self.order.len());
            let seeds = self.order[self.cursor..end].to_vec();
            self.cursor = end;
            (seeds, None, None)
        };

        let computed = py
            .allow_threads(|| -> rill_core::Result<_> {
                let sampled = sampler::sample_k_hops_with_options(
                    &self.graph,
                    &seeds,
                    &self.num_neighbors,
                    self.seed.wrapping_add(self.epoch),
                    self.replace,
                )?;
                let features = tensor::assemble_feature_tensor(&self.features, &sampled.nodes)?;
                let edge_index = tensor::assemble_edge_index(&sampled.edge_index)?;
                let edge_attr = self
                    .edge_features
                    .as_ref()
                    .map(|ef| tensor::assemble_feature_tensor(&ef.matrix, &sampled.edge_ids))
                    .transpose()?;
                let node_ids = tensor::assemble_node_ids(&sampled.nodes);
                let labels = self
                    .labels
                    .as_ref()
                    .filter(|_| selected_links.is_none())
                    .map(|labels| {
                        let seed_nodes = &sampled.nodes[..sampled.batch_size];
                        tensor::assemble_labels(&labels.values, labels.width, seed_nodes)
                    })
                    .transpose()?;
                let edge_label_index = selected_links
                    .as_ref()
                    .map(|links| {
                        let node_to_local: HashMap<u32, u32> = sampled
                            .nodes
                            .iter()
                            .enumerate()
                            .map(|(index, &node)| (node, index as u32))
                            .collect();
                        let local_links: Vec<[u32; 2]> = links
                            .iter()
                            .map(|[src, dst]| {
                                [
                                    *node_to_local.get(src).expect("link source is a seed"),
                                    *node_to_local.get(dst).expect("link target is a seed"),
                                ]
                            })
                            .collect();
                        tensor::assemble_edge_index(&local_links)
                    })
                    .transpose()?;
                Ok((
                    sampled.batch_size,
                    features,
                    edge_index,
                    edge_attr,
                    node_ids,
                    labels,
                    edge_label_index,
                ))
            })
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let (
            sampled_node_batch_size,
            features,
            edge_index,
            edge_attr,
            node_ids,
            labels,
            edge_label_index,
        ) = computed;
        let selected_label_ids: Option<Vec<u32>> = selected_link_ids
            .as_ref()
            .map(|link_ids| {
                link_ids
                    .iter()
                    .map(|&index| {
                        u32::try_from(index).map_err(|_| {
                            PyValueError::new_err("edge_label_index has too many links")
                        })
                    })
                    .collect()
            })
            .transpose()?;
        let batch_size = selected_links
            .as_ref()
            .map_or(sampled_node_batch_size, Vec::len);

        let batch = PyDict::new_bound(py);
        batch.set_item("x", features.into_pyarray_bound(py))?;
        batch.set_item("edge_index", edge_index.into_pyarray_bound(py))?;
        if let (Some(ef), Some(selected)) = (&self.edge_features, edge_attr) {
            if ef.is_vector {
                let values = Array1::from_iter(selected.column(0).iter().copied());
                batch.set_item("edge_attr", values.into_pyarray_bound(py))?;
            } else {
                batch.set_item("edge_attr", selected.into_pyarray_bound(py))?;
            }
        }
        batch.set_item("n_id", node_ids.into_pyarray_bound(py))?;
        batch.set_item("batch_size", batch_size)?;
        if let (Some(edge_label_index), Some(input_ids), Some(link_ids)) = (
            edge_label_index,
            selected_link_ids.as_ref(),
            selected_label_ids.as_ref(),
        ) {
            batch.set_item("edge_label_index", edge_label_index.into_pyarray_bound(py))?;
            batch.set_item(
                "input_id",
                Array1::from_iter(input_ids.iter().map(|&index| index as i64))
                    .into_pyarray_bound(py),
            )?;
            if let Some(link_labels) = &self.link_labels {
                match link_labels {
                    LinkLabels::Integer(labels) => {
                        let selected =
                            tensor::assemble_labels(&labels.values, labels.width, link_ids)
                                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                        if labels.is_vector {
                            batch.set_item(
                                "edge_label",
                                Array1::from_iter(selected.column(0).iter().copied())
                                    .into_pyarray_bound(py),
                            )?;
                        } else {
                            batch.set_item("edge_label", selected.into_pyarray_bound(py))?;
                        }
                    }
                    LinkLabels::Float(labels) => {
                        let selected =
                            assemble_float_labels(&labels.values, labels.width, link_ids)
                                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                        if labels.is_vector {
                            batch.set_item(
                                "edge_label",
                                Array1::from_iter(selected.column(0).iter().copied())
                                    .into_pyarray_bound(py),
                            )?;
                        } else {
                            batch.set_item("edge_label", selected.into_pyarray_bound(py))?;
                        }
                    }
                }
            }
        }

        if let (Some(labels), Some(selected)) = (&self.labels, labels) {
            if labels.is_vector {
                let values = Array1::from_iter(selected.column(0).iter().copied());
                batch.set_item("y", values.into_pyarray_bound(py))?;
            } else {
                batch.set_item("y", selected.into_pyarray_bound(py))?;
            }
        }
        Ok(Some(batch.unbind()))
    }
}

fn get_value<'py>(data: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(dict) = data.downcast::<PyDict>() {
        dict.get_item(name)?
            .ok_or_else(|| PyKeyError::new_err(format!("{name} is required")))
    } else {
        data.getattr(name)
    }
}

fn optional_value<'py>(
    data: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if let Ok(dict) = data.downcast::<PyDict>() {
        let value = dict.get_item(name)?;
        Ok(value.filter(|value| !value.is_none()))
    } else if data.hasattr(name)? {
        let value = data.getattr(name)?;
        if value.is_none() {
            Ok(None)
        } else {
            Ok(Some(value))
        }
    } else {
        Ok(None)
    }
}

fn numpy_array<'py>(py: Python<'py>, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let mut value = value.clone();
    for method in ["detach", "cpu"] {
        if value.hasattr(method)? {
            value = value.call_method0(method)?;
        }
    }
    if value.hasattr("numpy")? {
        value = value.call_method0("numpy")?;
    }
    py.import_bound("numpy")?
        .getattr("asarray")?
        .call1((value,))
}

fn array_shape(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    numpy_array(py, value)?
        .getattr("shape")?
        .extract::<Vec<usize>>()
}

fn array_i64(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let array = numpy_array(py, value)?;
    array_i64_from_array(py, &array)
}

fn array_f32(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    let array = numpy_array(py, value)?;
    let array = numpy_array_as(py, &array, "float32")?;
    let array = array
        .downcast::<PyArrayDyn<f32>>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let readonly = array.readonly();
    let values = readonly
        .as_slice()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(values.to_vec())
}

fn parse_link_labels(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    num_links: usize,
) -> PyResult<LinkLabels> {
    let shape = array_shape(py, value)?;
    if !(shape.len() == 1 || shape.len() == 2) || shape[0] != num_links {
        return Err(PyValueError::new_err(
            "edge_label must have shape (num_links,) or (num_links, num_targets)",
        ));
    }
    let width = shape.get(1).copied().unwrap_or(1);
    if width == 0 {
        return Err(PyValueError::new_err(
            "edge_label must contain at least one target",
        ));
    }
    let array = numpy_array(py, value)?;
    let kind = array
        .getattr("dtype")?
        .getattr("kind")?
        .extract::<String>()?;
    match kind.as_str() {
        "i" | "u" => {
            let values = array_i64(py, value)?;
            if values.len() != num_links * width {
                return Err(PyValueError::new_err("edge_label has an invalid shape"));
            }
            Ok(LinkLabels::Integer(Labels {
                values,
                width,
                is_vector: shape.len() == 1,
            }))
        }
        "f" | "b" => {
            let values = array_f32(py, value)?;
            if values.len() != num_links * width {
                return Err(PyValueError::new_err("edge_label has an invalid shape"));
            }
            Ok(LinkLabels::Float(FloatLabels {
                values,
                width,
                is_vector: shape.len() == 1,
            }))
        }
        _ => Err(PyValueError::new_err(
            "edge_label must contain numeric values",
        )),
    }
}

fn assemble_float_labels(
    labels: &[f32],
    width: usize,
    link_ids: &[u32],
) -> rill_core::Result<ndarray::Array2<f32>> {
    if width == 0 || !labels.chunks_exact(width).remainder().is_empty() {
        return Err(rill_core::RillError::TensorAssembly(
            "edge labels must contain complete rows".into(),
        ));
    }
    let num_links = labels.len() / width;
    let mut selected = Vec::with_capacity(link_ids.len() * width);
    for &link in link_ids {
        if link as usize >= num_links {
            return Err(rill_core::RillError::TensorAssembly(format!(
                "edge label row index {link} is out of range"
            )));
        }
        let start = link as usize * width;
        selected.extend_from_slice(&labels[start..start + width]);
    }
    ndarray::Array2::from_shape_vec((link_ids.len(), width), selected)
        .map_err(|error| rill_core::RillError::TensorAssembly(error.to_string()))
}

fn array_u32(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    let array = numpy_array(py, value)?;
    let kind = array
        .getattr("dtype")?
        .getattr("kind")?
        .extract::<String>()?;
    match kind.as_str() {
        "i" => {
            let array = numpy_array_as(py, &array, "int64")?;
            let array = array
                .downcast::<PyArrayDyn<i64>>()
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            let readonly = array.readonly();
            let values = readonly
                .as_slice()
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            values
                .par_iter()
                .map(|&value| {
                    u32::try_from(value).map_err(|_| {
                        PyValueError::new_err("edge_index values must be non-negative u32 node IDs")
                    })
                })
                .collect()
        }
        "u" => {
            let array = numpy_array_as(py, &array, "uint64")?;
            let array = array
                .downcast::<PyArrayDyn<u64>>()
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            let readonly = array.readonly();
            let values = readonly
                .as_slice()
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            values
                .par_iter()
                .map(|&value| {
                    u32::try_from(value).map_err(|_| {
                        PyValueError::new_err("edge_index values must be non-negative u32 node IDs")
                    })
                })
                .collect()
        }
        _ => Err(PyValueError::new_err(
            "edge_index must contain integer node IDs",
        )),
    }
}

fn array_i64_from_array(py: Python<'_>, array: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let kind = array
        .getattr("dtype")?
        .getattr("kind")?
        .extract::<String>()?;
    match kind.as_str() {
        "i" => {
            let array = numpy_array_as(py, array, "int64")?;
            let array = array
                .downcast::<PyArrayDyn<i64>>()
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            let readonly = array.readonly();
            let values = readonly
                .as_slice()
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            Ok(values.to_vec())
        }
        "u" => {
            let array = numpy_array_as(py, array, "uint64")?;
            let array = array
                .downcast::<PyArrayDyn<u64>>()
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            let readonly = array.readonly();
            let values = readonly
                .as_slice()
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            values
                .iter()
                .map(|&value| {
                    i64::try_from(value)
                        .map_err(|_| PyValueError::new_err("integer value exceeds i64 range"))
                })
                .collect()
        }
        _ => Err(PyValueError::new_err("expected an integer array")),
    }
}

fn array_input_nodes(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    num_nodes: usize,
) -> PyResult<Vec<u32>> {
    let array = numpy_array(py, value)?;
    let kind = array
        .getattr("dtype")?
        .getattr("kind")?
        .extract::<String>()?;
    if kind == "b" {
        let array = numpy_array_as(py, &array, "bool_")?;
        let array = array
            .downcast::<PyArrayDyn<bool>>()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let readonly = array.readonly();
        let mask = readonly
            .as_slice()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        if mask.len() != num_nodes {
            return Err(PyValueError::new_err(
                "boolean input_nodes mask must have one value per graph node",
            ));
        }
        return mask
            .iter()
            .enumerate()
            .filter_map(|(node, &include)| include.then_some(node))
            .map(|node| {
                u32::try_from(node)
                    .map_err(|_| PyValueError::new_err("input_nodes mask is too long"))
            })
            .collect();
    }

    array_i64_from_array(py, &array)?
        .into_iter()
        .map(|node| {
            u32::try_from(node).map_err(|_| {
                PyValueError::new_err("input_nodes must contain non-negative node IDs")
            })
        })
        .collect()
}

struct PyArrayOwner(Option<Py<PyArrayDyn<f32>>>);

impl Drop for PyArrayOwner {
    fn drop(&mut self) {
        if let Some(array) = self.0.take() {
            Python::with_gil(|_| drop(array));
        }
    }
}

fn borrowed_feature_matrix(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    num_rows: u32,
    num_cols: u32,
) -> PyResult<FeatureMatrix> {
    let array = numpy_array(py, value)?;
    let array = numpy_array_as(py, &array, "float32")?;
    let array = array
        .downcast::<PyArrayDyn<f32>>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let readonly = array.readonly();
    let slice = readonly
        .as_slice()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let ptr = slice.as_ptr();
    let len = slice.len();
    drop(readonly);

    let owner: Arc<dyn Send + Sync> = Arc::new(PyArrayOwner(Some(array.clone().unbind())));
    // SAFETY: `ptr` and `len` come from a contiguous C-order `PyArrayDyn<f32>` whose
    // reference is kept alive by `owner` for the lifetime of `FeatureMatrix`.
    unsafe { FeatureMatrix::from_borrowed(owner, ptr, len, num_rows, num_cols) }
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

fn numpy_array_as<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let numpy = py.import_bound("numpy")?;
    let kwargs = PyDict::new_bound(py);
    kwargs.set_item("copy", false)?;
    kwargs.set_item("order", "C")?;
    array.call_method("astype", (numpy.getattr(dtype)?,), Some(&kwargs))
}

#[pymodule]
fn _rill(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RillLoader>()?;
    module.add_class::<RillHeteroLoader>()?;
    Ok(())
}
