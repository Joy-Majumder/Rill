//! Native graph sampling backend for the Python package.

// PyO3's generated wrappers trigger this false positive for PyResult methods.
#![allow(clippy::useless_conversion)]

use ndarray::Array1;
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyModule};
use rand::prelude::SliceRandom;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rayon::prelude::*;
use rill_core::graph::features::FeatureMatrix;
use rill_core::{graph::Graph, sampler, tensor};
use std::sync::Arc;

struct Labels {
    values: Vec<i64>,
    width: usize,
    is_vector: bool,
}

struct EdgeFeatures {
    matrix: FeatureMatrix,
    is_vector: bool,
}

#[pyclass]
struct RillLoader {
    graph: Graph,
    features: FeatureMatrix,
    edge_features: Option<EdgeFeatures>,
    labels: Option<Labels>,
    input_nodes: Vec<u32>,
    order: Vec<u32>,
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
    #[pyo3(signature = (data, num_neighbors, batch_size=1024, shuffle=true, seed=42, input_nodes=None, replace=false))]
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

        let requested_nodes = if let Some(nodes) = input_nodes {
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
        self.input_nodes.len().div_ceil(self.batch_size)
    }

    fn reset(&mut self) {
        self.order.clone_from(&self.input_nodes);
        self.cursor = 0;
        if self.shuffle {
            let mut rng = SmallRng::seed_from_u64(self.seed.wrapping_add(self.epoch));
            self.order.shuffle(&mut rng);
        }
        self.epoch = self.epoch.wrapping_add(1);
    }

    fn next_batch(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        if self.cursor >= self.order.len() {
            return Ok(None);
        }
        let end = self
            .cursor
            .saturating_add(self.batch_size)
            .min(self.order.len());
        let seeds = self.order[self.cursor..end].to_vec();
        self.cursor = end;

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
                    .map(|labels| {
                        let seed_nodes = &sampled.nodes[..sampled.batch_size];
                        tensor::assemble_labels(&labels.values, labels.width, seed_nodes)
                    })
                    .transpose()?;
                Ok((
                    sampled.batch_size,
                    features,
                    edge_index,
                    edge_attr,
                    node_ids,
                    labels,
                ))
            })
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let (batch_size, features, edge_index, edge_attr, node_ids, labels) = computed;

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
    Ok(())
}
