use rill_core::graph::{features::FeatureMatrix, Graph};
use rill_core::sampler::sample_k_hops;
use std::hint::black_box;
use std::time::Instant;

fn synthetic_graph(num_nodes: u32, avg_degree: u32, feat_dim: u32) -> (Graph, FeatureMatrix) {
    let num_edges = (num_nodes as usize) * (avg_degree as usize);
    let mut src = Vec::with_capacity(num_edges);
    let mut dst = Vec::with_capacity(num_edges);
    for node in 0..num_nodes {
        for offset in 1..=avg_degree {
            src.push((node.wrapping_add(offset * 7919)) % num_nodes);
            dst.push(node);
        }
    }
    let graph = Graph::from_coo_csc(num_nodes, &src, &dst, None).unwrap();
    let features = FeatureMatrix::from_dense(
        vec![1.0; (num_nodes as usize) * (feat_dim as usize)],
        num_nodes,
        feat_dim,
    )
    .unwrap();
    (graph, features)
}

fn bench(name: &str, iters: u32, mut f: impl FnMut()) {
    for _ in 0..5 {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    let per_iter_us = elapsed.as_secs_f64() * 1e6 / f64::from(iters);
    println!("{name}: {per_iter_us:.1} us/iter ({iters} iters)");
}

fn main() {
    println!(
        "rayon_threads={}, available_parallelism={:?}",
        rayon::current_num_threads(),
        std::thread::available_parallelism()
    );
    let (graph, features) = synthetic_graph(50_000, 20, 64);
    let seeds: Vec<u32> = (0..256).collect();
    let fanouts = [10, 10];

    bench("sample_2hop_batch256", 50, || {
        let out = sample_k_hops(
            black_box(&graph),
            black_box(&seeds),
            black_box(&fanouts),
            42,
        )
        .unwrap();
        black_box(out);
    });

    let sample = sample_k_hops(&graph, &seeds, &fanouts, 42).unwrap();
    bench("gather_features_2hop_batch256", 50, || {
        let mat = features.gather(black_box(&sample.nodes)).unwrap();
        black_box(mat);
    });
}
