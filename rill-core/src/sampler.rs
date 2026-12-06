//! Deterministic parallel inbound neighbor sampling.

use crate::graph::{CsrGraph, Graph};
use crate::{Result, RillError};
use rand::prelude::*;
use rand::rngs::SmallRng;
use rand::seq::index;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

const PARALLEL_FRONTIER_MIN: usize = 512;
const PARALLEL_SAMPLE_WORK_MIN: usize = 8_192;
const PARALLEL_TARGET_MIN_CHUNK: usize = 32;
const MAX_SCRATCH_CAPACITY: usize = 65_536;
const DENSE_NODE_LOOKUP_MAX: usize = 65_536;
const UNMAPPED_NODE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
pub struct SampleConfig {
    pub num_neighbors: u32,
    pub replace: bool,
    pub seed: u64,
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self {
            num_neighbors: 10,
            replace: false,
            seed: 42,
        }
    }
}

/// A sampled subgraph. `nodes` starts with unique seed nodes; `edge_index`
/// contains local `[source, target]` pairs into that node list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleOutput {
    pub nodes: Vec<u32>,
    pub edge_index: Vec<[u32; 2]>,
    pub edge_ids: Vec<u32>,
    pub batch_size: usize,
}

/// Sample neighbors for each node in a batch, using independent per-node RNGs.
pub fn sample_neighbors(
    graph: &CsrGraph,
    batch: &[u32],
    config: SampleConfig,
) -> Result<(Vec<u32>, Vec<u32>)> {
    validate_nodes(batch, graph.num_nodes)?;
    let results: Vec<Vec<(u32, u32)>> = batch
        .par_iter()
        .enumerate()
        .map(|(position, &node)| {
            let start = graph.indptr[node as usize] as usize;
            let neighbors = &graph.indices[start..graph.indptr[node as usize + 1] as usize];
            let sampled = choose(
                neighbors,
                config.num_neighbors,
                config.replace,
                node_seed(config.seed, position as u64, u64::from(node)),
            );
            sampled
                .into_iter()
                .map(|(neighbor, offset)| (neighbor, (start + offset) as u32))
                .collect()
        })
        .collect();

    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    for result in results {
        for (node, edge) in result {
            nodes.push(node);
            edges.push(edge);
        }
    }
    Ok((nodes, edges))
}

/// Build a compact, multi-hop inbound sampled subgraph without replacement.
pub fn sample_k_hops(
    graph: &Graph,
    seeds: &[u32],
    num_neighbors: &[u32],
    seed: u64,
) -> Result<SampleOutput> {
    sample_k_hops_with_options(graph, seeds, num_neighbors, seed, false)
}

/// Build a compact, multi-hop inbound sampled subgraph with configurable replacement.
pub fn sample_k_hops_with_options(
    graph: &Graph,
    seeds: &[u32],
    num_neighbors: &[u32],
    seed: u64,
    replace: bool,
) -> Result<SampleOutput> {
    if num_neighbors.is_empty() {
        return Err(RillError::InvalidArgument(
            "num_neighbors must contain at least one hop".into(),
        ));
    }
    validate_nodes(seeds, graph.num_nodes())?;

    let local_capacity = seeds
        .len()
        .saturating_mul((num_neighbors[0] as usize).saturating_add(1))
        .min(graph.num_nodes() as usize)
        .min(MAX_SCRATCH_CAPACITY);
    let mut nodes = Vec::with_capacity(local_capacity);
    let mut node_to_local = LocalNodeIndex::new(graph.num_nodes(), local_capacity);
    let mut frontier = Vec::with_capacity(seeds.len());
    for &node in seeds {
        if node_to_local.get(node).is_none() {
            let local = nodes.len() as u32;
            nodes.push(node);
            node_to_local.insert(node, local);
            frontier.push(node);
        }
    }
    let batch_size = nodes.len();
    let graph_nodes = graph.num_nodes() as usize;
    let mut edge_index = Vec::new();
    let has_edge_ids = graph.has_edge_attr();
    let mut edge_ids = Vec::new();
    let mut next_frontier_seen = FrontierSeen::new(graph.num_nodes(), local_capacity);

    for (hop, &fanout) in num_neighbors.iter().enumerate() {
        let hop_edge_count = sampled_edge_count(graph, &frontier, fanout, replace);
        edge_index.reserve(hop_edge_count);
        if has_edge_ids {
            edge_ids.reserve(hop_edge_count);
        }
        let next_capacity = hop_edge_count.min(graph_nodes).min(MAX_SCRATCH_CAPACITY);
        let mut next_frontier = Vec::with_capacity(next_capacity);
        next_frontier_seen.begin_hop();

        if !should_sample_in_parallel(frontier.len(), hop_edge_count) {
            for (position, &target) in frontier.iter().enumerate() {
                let (neighbors, target_edge_ids) = graph.neighbors_in_with_edges(target);
                let target_local = node_to_local
                    .get(target)
                    .expect("frontier nodes have local indices");
                if !replace && neighbors.len() <= fanout as usize {
                    let chosen_edges = target_edge_ids.map(Cow::Borrowed);
                    append_sources(
                        neighbors.iter().copied(),
                        chosen_edges.as_deref(),
                        target_local,
                        &mut node_to_local,
                        &mut nodes,
                        &mut edge_index,
                        &mut edge_ids,
                        &mut next_frontier,
                        &mut next_frontier_seen,
                    );
                } else {
                    let selected = choose(
                        neighbors,
                        fanout,
                        replace,
                        node_seed(seed, hop as u64, (position as u64) << 32 | target as u64),
                    );
                    let chosen_edges: Option<Vec<u32>> = target_edge_ids
                        .map(|ids| selected.iter().map(|&(_, offset)| ids[offset]).collect());
                    append_sources(
                        selected.into_iter().map(|(node, _)| node),
                        chosen_edges.as_deref(),
                        target_local,
                        &mut node_to_local,
                        &mut nodes,
                        &mut edge_index,
                        &mut edge_ids,
                        &mut next_frontier,
                        &mut next_frontier_seen,
                    );
                }
            }
        } else {
            type SampledTarget<'a> = (u32, Cow<'a, [u32]>, Option<Cow<'a, [u32]>>);
            let sampled: Vec<SampledTarget<'_>> = frontier
                .par_iter()
                .enumerate()
                .with_min_len(PARALLEL_TARGET_MIN_CHUNK)
                .map(|(position, &target)| {
                    let (neighbors, target_edge_ids) = graph.neighbors_in_with_edges(target);
                    if !replace && neighbors.len() <= fanout as usize {
                        (
                            target,
                            Cow::Borrowed(neighbors),
                            target_edge_ids.map(Cow::Borrowed),
                        )
                    } else {
                        let selected = choose(
                            neighbors,
                            fanout,
                            replace,
                            node_seed(seed, hop as u64, (position as u64) << 32 | target as u64),
                        );
                        let chosen_edges = target_edge_ids.map(|ids| {
                            Cow::Owned(selected.iter().map(|&(_, offset)| ids[offset]).collect())
                        });
                        let chosen_nodes =
                            Cow::Owned(selected.into_iter().map(|(node, _)| node).collect());
                        (target, chosen_nodes, chosen_edges)
                    }
                })
                .collect();

            for (target, sources, chosen_edges) in sampled {
                append_sources(
                    sources.iter().copied(),
                    chosen_edges.as_deref(),
                    node_to_local
                        .get(target)
                        .expect("frontier nodes have local indices"),
                    &mut node_to_local,
                    &mut nodes,
                    &mut edge_index,
                    &mut edge_ids,
                    &mut next_frontier,
                    &mut next_frontier_seen,
                );
            }
        }
        frontier = next_frontier;
    }

    Ok(SampleOutput {
        nodes,
        edge_index,
        edge_ids,
        batch_size,
    })
}

fn should_sample_in_parallel(frontier_len: usize, estimated_work: usize) -> bool {
    frontier_len >= PARALLEL_FRONTIER_MIN && estimated_work >= PARALLEL_SAMPLE_WORK_MIN
}

fn sampled_edge_count(graph: &Graph, frontier: &[u32], fanout: u32, replace: bool) -> usize {
    frontier.iter().fold(0usize, |count, &target| {
        let degree = graph.neighbors_in(target).len();
        let sampled = if replace && degree > 0 {
            fanout as usize
        } else {
            degree.min(fanout as usize)
        };
        count.saturating_add(sampled)
    })
}

#[allow(clippy::too_many_arguments)]
fn append_sources(
    sources: impl IntoIterator<Item = u32>,
    chosen_edges: Option<&[u32]>,
    target_local: u32,
    node_to_local: &mut LocalNodeIndex,
    nodes: &mut Vec<u32>,
    edge_index: &mut Vec<[u32; 2]>,
    edge_ids: &mut Vec<u32>,
    next_frontier: &mut Vec<u32>,
    next_frontier_seen: &mut FrontierSeen,
) {
    for (idx, source) in sources.into_iter().enumerate() {
        let source_local = match node_to_local.get(source) {
            Some(local) => local,
            None => {
                let local = nodes.len() as u32;
                nodes.push(source);
                node_to_local.insert(source, local);
                local
            }
        };
        edge_index.push([source_local, target_local]);
        if let Some(ids) = chosen_edges {
            edge_ids.push(ids[idx]);
        }
        if next_frontier_seen.insert(source) {
            next_frontier.push(source);
        }
    }
}

enum LocalNodeIndex {
    Dense(Vec<u32>),
    Sparse(HashMap<u32, u32>),
}

impl LocalNodeIndex {
    fn new(num_nodes: u32, capacity: usize) -> Self {
        if num_nodes as usize <= DENSE_NODE_LOOKUP_MAX {
            Self::Dense(vec![UNMAPPED_NODE; num_nodes as usize])
        } else {
            Self::Sparse(HashMap::with_capacity(capacity))
        }
    }

    fn get(&self, node: u32) -> Option<u32> {
        match self {
            Self::Dense(indices) => {
                let local = indices[node as usize];
                (local != UNMAPPED_NODE).then_some(local)
            }
            Self::Sparse(indices) => indices.get(&node).copied(),
        }
    }

    fn insert(&mut self, node: u32, local: u32) {
        match self {
            Self::Dense(indices) => indices[node as usize] = local,
            Self::Sparse(indices) => {
                indices.insert(node, local);
            }
        }
    }
}

enum FrontierSeen {
    Dense {
        generations: Vec<u32>,
        generation: u32,
    },
    Sparse(HashSet<u32>),
}

impl FrontierSeen {
    fn new(num_nodes: u32, capacity: usize) -> Self {
        if num_nodes as usize <= DENSE_NODE_LOOKUP_MAX {
            Self::Dense {
                generations: vec![0; num_nodes as usize],
                generation: 0,
            }
        } else {
            Self::Sparse(HashSet::with_capacity(capacity))
        }
    }

    fn begin_hop(&mut self) {
        match self {
            Self::Dense {
                generations,
                generation,
            } => {
                *generation = generation.wrapping_add(1);
                if *generation == 0 {
                    generations.fill(0);
                    *generation = 1;
                }
            }
            Self::Sparse(nodes) => nodes.clear(),
        }
    }

    fn insert(&mut self, node: u32) -> bool {
        match self {
            Self::Dense {
                generations,
                generation,
            } => {
                let previous = &mut generations[node as usize];
                if *previous == *generation {
                    false
                } else {
                    *previous = *generation;
                    true
                }
            }
            Self::Sparse(nodes) => nodes.insert(node),
        }
    }
}

fn validate_nodes(nodes: &[u32], num_nodes: u32) -> Result<()> {
    if let Some(&node) = nodes.iter().find(|&&node| node >= num_nodes) {
        return Err(RillError::InvalidArgument(format!(
            "node index {node} is outside the graph's node range"
        )));
    }
    Ok(())
}

fn choose(candidates: &[u32], count: u32, replace: bool, seed: u64) -> Vec<(u32, usize)> {
    if candidates.is_empty() || count == 0 {
        return Vec::new();
    }
    if replace {
        let mut rng = SmallRng::seed_from_u64(seed);
        return (0..count)
            .map(|_| {
                let index = rng.gen_range(0..candidates.len());
                (candidates[index], index)
            })
            .collect();
    }

    if count as usize >= candidates.len() {
        return candidates
            .iter()
            .copied()
            .enumerate()
            .map(|(i, n)| (n, i))
            .collect();
    }

    let mut rng = SmallRng::seed_from_u64(seed);
    index::sample(&mut rng, candidates.len(), count as usize)
        .into_iter()
        .map(|index| (candidates[index], index))
        .collect()
}

fn node_seed(seed: u64, first: u64, second: u64) -> u64 {
    let mut value = seed ^ first.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ second;
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_compact_inbound_edges_with_seeds_first() {
        let graph = Graph::from_coo(4, &[0, 2, 1], &[1, 1, 3], None).unwrap();
        let sample = sample_k_hops(&graph, &[1], &[2], 7).unwrap();
        assert_eq!(sample.nodes[0], 1);
        assert_eq!(sample.batch_size, 1);
        assert_eq!(sample.nodes.len(), 3);
        assert_eq!(sample.edge_index.len(), 2);
        for [source, target] in sample.edge_index {
            assert!(source < sample.nodes.len() as u32);
            assert_eq!(target, 0);
            assert_eq!(graph.neighbors_out(sample.nodes[source as usize]), &[1]);
        }
    }

    #[test]
    fn deduplicates_seed_nodes_and_validates_inputs() {
        let graph = Graph::from_coo(3, &[0, 1], &[1, 2], None).unwrap();
        let sample = sample_k_hops(&graph, &[1, 1], &[2], 1).unwrap();
        assert_eq!(sample.batch_size, 1);
        assert!(sample_k_hops(&graph, &[3], &[1], 1).is_err());
        assert!(sample_k_hops(&graph, &[1], &[], 1).is_err());
    }

    #[test]
    fn sampling_is_deterministic_and_single_fanout_does_not_repeat() {
        let graph = Graph::from_coo(8, &[0, 1, 2, 3, 4], &[7, 7, 7, 7, 7], None).unwrap();
        let first = sample_k_hops(&graph, &[7], &[3], 123).unwrap();
        let second = sample_k_hops(&graph, &[7], &[3], 123).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.edge_index.len(), 3);
        assert_eq!(first.nodes.len(), 4);
    }

    #[test]
    fn fanout_covering_degree_returns_all_neighbors_without_duplicates() {
        let neighbors = [3, 1, 4];
        let selected = choose(&neighbors, 10, false, 42);
        assert_eq!(selected, vec![(3, 0), (1, 1), (4, 2)],);
    }

    #[test]
    fn sampling_fewer_than_degree_returns_unique_neighbors() {
        let neighbors: Vec<u32> = (0..100).collect();
        let selected = choose(&neighbors, 10, false, 42);
        assert_eq!(selected.len(), 10);
        let unique: HashSet<u32> = selected.iter().map(|&(node, _)| node).collect();
        assert_eq!(unique.len(), selected.len());
        assert!(selected.iter().all(|&(node, _)| node < 100));
    }

    #[test]
    fn expands_multiple_hops_with_local_edge_indices() {
        let graph = Graph::from_coo(3, &[0, 1], &[1, 2], None).unwrap();
        let sample = sample_k_hops(&graph, &[2], &[1, 1], 9).unwrap();
        assert_eq!(sample.nodes, vec![2, 1, 0]);
        assert_eq!(sample.edge_index, vec![[1, 0], [2, 1]]);
    }

    #[test]
    fn parallel_frontier_keeps_self_loop_edges() {
        let nodes: Vec<u32> = (0..PARALLEL_FRONTIER_MIN as u32).collect();
        let graph = Graph::from_coo(nodes.len() as u32, &nodes, &nodes, None).unwrap();
        let sample = sample_k_hops(&graph, &nodes, &[1], 9).unwrap();
        assert_eq!(sample.nodes, nodes);
        assert_eq!(sample.edge_index.len(), PARALLEL_FRONTIER_MIN);
        for (index, edge) in sample.edge_index.iter().enumerate() {
            assert_eq!(edge, &[index as u32, index as u32]);
        }
    }

    #[test]
    fn parallel_sampling_threshold_accounts_for_actual_neighbor_work() {
        let low_degree_nodes: Vec<u32> = (0..PARALLEL_FRONTIER_MIN as u32).collect();
        let low_degree_graph = Graph::from_coo(
            low_degree_nodes.len() as u32,
            &low_degree_nodes,
            &low_degree_nodes,
            None,
        )
        .unwrap();
        let low_degree_work = sampled_edge_count(&low_degree_graph, &low_degree_nodes, 10, false);
        assert!(!should_sample_in_parallel(
            low_degree_nodes.len(),
            low_degree_work
        ));

        let target_count = (PARALLEL_FRONTIER_MIN * 2) as u32;
        let edge_count = target_count * 10;
        let sources: Vec<u32> = (target_count..target_count + edge_count).collect();
        let targets: Vec<u32> = (0..target_count).flat_map(|target| [target; 10]).collect();
        let high_work_graph =
            Graph::from_coo(target_count + edge_count, &sources, &targets, None).unwrap();
        let frontier: Vec<u32> = (0..target_count).collect();
        let high_work = sampled_edge_count(&high_work_graph, &frontier, 10, false);
        assert!(should_sample_in_parallel(frontier.len(), high_work));
    }

    #[test]
    fn parallel_sampling_is_deterministic_and_keeps_edge_ids_aligned() {
        let target_count = 1_024u32;
        let degree = 16u32;
        let mut sources = Vec::with_capacity((target_count * degree) as usize);
        let mut targets = Vec::with_capacity((target_count * degree) as usize);
        let mut edge_ids = Vec::with_capacity((target_count * degree) as usize);
        for target in 0..target_count {
            for offset in 0..degree {
                sources.push(target_count + target * degree + offset);
                targets.push(target);
                edge_ids.push(target * degree + offset);
            }
        }
        let graph = Graph::from_coo_csc(
            target_count + target_count * degree,
            &sources,
            &targets,
            Some(&edge_ids),
        )
        .unwrap();
        let frontier: Vec<u32> = (0..target_count).collect();
        let first = sample_k_hops_with_options(&graph, &frontier, &[8], 42, false).unwrap();
        let second = sample_k_hops_with_options(&graph, &frontier, &[8], 42, false).unwrap();

        assert_eq!(first, second);
        assert_eq!(first.edge_index.len(), (target_count * 8) as usize);
        assert_eq!(first.edge_ids.len(), first.edge_index.len());
        for (edge, &edge_id) in first.edge_index.iter().zip(&first.edge_ids) {
            let source = first.nodes[edge[0] as usize];
            let target = first.nodes[edge[1] as usize];
            assert_eq!(edge_id / degree, target);
            assert_eq!(source, target_count + edge_id);
        }
    }

    #[test]
    fn sparse_lookup_resets_seen_nodes_between_hops() {
        let last = DENSE_NODE_LOOKUP_MAX as u32;
        let graph = Graph::from_coo(last + 1, &[0, last], &[last, 0], None).unwrap();
        let sample = sample_k_hops(&graph, &[last], &[1, 1], 9).unwrap();
        assert_eq!(sample.nodes, vec![last, 0]);
        assert_eq!(sample.edge_index, vec![[1, 0], [0, 1]]);
    }

    #[test]
    fn keeps_expanding_frontier_nodes_seen_in_earlier_hops() {
        let graph = Graph::from_coo(2, &[0, 1], &[1, 0], None).unwrap();
        let sample = sample_k_hops(&graph, &[0], &[1, 1, 1], 9).unwrap();
        assert_eq!(sample.nodes, vec![0, 1]);
        assert_eq!(sample.edge_index, vec![[1, 0], [0, 1], [1, 0]]);
    }

    #[test]
    fn samples_with_replacement_and_tracks_edge_ids() {
        let graph = Graph::from_coo_csc(4, &[0, 2, 1], &[1, 1, 3], Some(&[10, 20, 30])).unwrap();
        let sample = sample_k_hops_with_options(&graph, &[1], &[5], 42, true).unwrap();
        assert_eq!(sample.edge_index.len(), 5);
        assert_eq!(sample.edge_ids.len(), 5);
        for &eid in &sample.edge_ids {
            assert!(eid == 10 || eid == 20);
        }
    }
}
