//! Evaluation stage: how good is the embedding space *for comparison*?
//!
//! There is no ground-truth "comparability" label, so we score the space by the
//! proxies a good comp-space must satisfy, all leave-one-out on held-out (val)
//! query accounts:
//!
//!   1. Comp-valuation utility — retrieve k neighbours by a metric, predict the
//!      query's value as the *unweighted* mean of neighbours' level-adjusted
//!      values (a metric-agnostic rule, so only *which* neighbours the metric
//!      picks matters), and report MAE. Compared across four spaces:
//!        * phi     — distance in the learned embedding (member 0)
//!        * raw     — distance in the standardized continuous features
//!        * spatial — nearest by ground distance (the prefilter alone)
//!        * random  — random comps within radius (the floor)
//!      Also the per-query Spearman( metric distance , |value gap| ): does the
//!      metric *order* candidates by how good a comp they are?
//!
//!   2. Cross-member stability — Jaccard overlap of the top-k phi-neighbour sets
//!      between two independently trained members. Tests whether the comparison
//!      ranking is reproducible or a per-seed artifact.
//!
//! The level adjustment is a per-year global constant (recovered from g), shared
//! by every method, so it never favours one metric over another.

use std::collections::HashSet;
use std::path::PathBuf;

use anyhow::{Result, bail};
use kiddo::{KdTree, SquaredEuclidean};
use tch::{Device, Kind, Tensor};

use crate::features::{self, FeatureSpec, RawData, Tensors};
use crate::model::Tower;

const EARTH_R_M: f64 = 6_371_000.0;
/// Cap on candidates used for the per-query Spearman (keeps the sort cheap).
const SPEARMAN_CAP: usize = 256;

pub struct Args {
    pub weights: PathBuf,
    pub input: PathBuf,
    pub k: usize,
    pub radius_km: f64,
    pub queries: usize,
    pub seed: u64,
}

/// Minimal xorshift64 RNG (local copy; train's is private).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// φ for every row, batched on the GPU, returned flat as `[n * dim]` + `dim`.
fn embed_all(model: &Tower, t: &Tensors, n: usize, device: Device) -> (Vec<f32>, usize) {
    let bs = 16384i64;
    let mut out: Vec<f32> = Vec::with_capacity(n * 64);
    let mut dim = 0usize;
    tch::no_grad(|| {
        let mut start = 0i64;
        while start < n as i64 {
            let end = (start + bs).min(n as i64);
            let idx = Tensor::arange_start(start, end, (Kind::Int64, device));
            let phi = model.phi(
                &t.cont.index_select(0, &idx),
                &t.fourier.index_select(0, &idx),
                &t.zoning.index_select(0, &idx),
                &t.nbhd.index_select(0, &idx),
                &t.h3.index_select(0, &idx),
                false,
            );
            dim = phi.size()[1] as usize;
            let host: Vec<f32> = Vec::try_from(phi.reshape([-1]).to_device(Device::Cpu)).unwrap();
            out.extend(host);
            start = end;
        }
    });
    (out, dim)
}

/// Average-rank transform (ties share their mean rank).
fn rankdata(v: &[f64]) -> Vec<f64> {
    let n = v.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            r[k] = avg;
        }
        i = j + 1;
    }
    r
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for i in 0..a.len() {
        let (x, y) = (a[i] - ma, b[i] - mb);
        num += x * y;
        da += x * x;
        db += y * y;
    }
    if da <= 0.0 || db <= 0.0 {
        0.0
    } else {
        num / (da.sqrt() * db.sqrt())
    }
}

fn spearman(a: &[f64], b: &[f64]) -> f64 {
    pearson(&rankdata(a), &rankdata(b))
}

/// Squared L2 between rows `i` and `j` of a flat `[_ * dim]` host matrix.
fn dist2(m: &[f32], dim: usize, i: usize, j: usize) -> f64 {
    let (oi, oj) = (i * dim, j * dim);
    (0..dim)
        .map(|d| (m[oi + d] - m[oj + d]) as f64)
        .map(|d| d * d)
        .sum()
}

pub fn run(args: &Args) -> Result<()> {
    let device = Device::cuda_if_available();
    let spec = FeatureSpec::load(&args.weights.with_extension("spec.json"))?;
    let raw = RawData::from_parquet(&args.input)?;
    let t = features::build_tensors(&raw, &spec, device);

    let ens = crate::infer::load_ensemble(&args.weights, &spec, device)?;
    let n_members = ens.models.len();
    println!("loaded {n_members} member(s); embedding all rows...");

    // Member-0 φ (the retrieval space), and a second member for the stability test.
    let (phi0, dim) = embed_all(&ens.models[0], &t, raw.n, device);
    let phi1 = if n_members > 1 {
        Some(embed_all(&ens.models[1], &t, raw.n, device).0)
    } else {
        None
    };

    // Ensemble g -> per-year price level (the shared, method-agnostic adjustment).
    let g = crate::infer::ensemble_g(&ens, &t, raw.n, device);
    let level = crate::infer::price_level(&raw.year, &raw.log_value, &g);
    let lvl = |y: i32| level.get(&y).copied().unwrap_or(0.0);

    // Standardized continuous features (the raw-distance baseline space).
    let dc = t.cont.size()[1] as usize;
    let cont: Vec<f32> = Vec::try_from(t.cont.to_device(Device::Cpu).reshape([-1])).unwrap();

    // Spatial index over a local equirectangular projection (metres).
    let lat0 = (spec.lat_min + spec.lat_max) / 2.0;
    let mx = EARTH_R_M * lat0.to_radians().cos();
    let proj = |lat: f64, lon: f64| {
        [
            mx * (lon - spec.lon_min).to_radians(),
            EARTH_R_M * (lat - lat0).to_radians(),
        ]
    };
    // Deterministic sub-metre jitter: many property-years share exact coordinates
    // (same account over time), which overflows the KD-tree's tie bucket; the
    // jitter is far below the km-scale radius so it is irrelevant to the result.
    let jitter = |i: usize| -> [f64; 2] {
        let mut z = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let a = (z & 0xFFFF_FFFF) as f64 / u32::MAX as f64 - 0.5;
        let b = ((z >> 32) & 0xFFFF_FFFF) as f64 / u32::MAX as f64 - 0.5;
        [a, b]
    };
    let mut tree = KdTree::<f64, 2>::new();
    for i in 0..raw.n {
        let mut xy = proj(raw.lat[i], raw.lon[i]);
        let j = jitter(i);
        xy[0] += j[0];
        xy[1] += j[1];
        tree.add(&xy, i as u64);
    }

    // Query set: evenly sampled held-out (val) accounts.
    let val_rows: Vec<usize> = (0..raw.n)
        .filter(|&i| features::account_is_val(&raw.account[i]))
        .collect();
    if val_rows.is_empty() {
        bail!("no held-out (val) rows to query");
    }
    let step = (val_rows.len() / args.queries.max(1)).max(1);
    let queries: Vec<usize> = val_rows.iter().copied().step_by(step).collect();

    let methods = ["phi", "raw", "spatial", "random"];
    let mut abs_err = [0.0f64; 4];
    let mut rho_sum = [0.0f64; 4]; // spearman accumulators (random left at 0)
    // Non-value attribute coherence of the top-k neighbours, per method:
    // [zoning match-rate, neighbourhood match-rate, age MAE (yrs), log-lot MAE].
    let mut z_match = [0.0f64; 4];
    let mut nb_match = [0.0f64; 4];
    let mut age_ae = [0.0f64; 4];
    let mut lot_ae = [0.0f64; 4];
    let mut used = 0usize;
    let mut skipped = 0usize;
    let mut cand_total = 0usize;
    let mut jaccard_sum = 0.0;
    let mut jaccard_n = 0usize;
    let r2 = (args.radius_km * 1000.0).powi(2);
    let mut rng = Rng(args.seed | 1);

    for &q in &queries {
        let xy = proj(raw.lat[q], raw.lon[q]);
        // Candidates within radius, excluding the query's own account.
        let mut cand: Vec<usize> = Vec::new();
        let mut sp_d2: Vec<f64> = Vec::new();
        for nn in tree.within_unsorted::<SquaredEuclidean>(&xy, r2) {
            let row = nn.item as usize;
            if raw.account[row] == raw.account[q] {
                continue;
            }
            cand.push(row);
            sp_d2.push(nn.distance);
        }
        if cand.len() < args.k {
            skipped += 1;
            continue;
        }
        used += 1;
        cand_total += cand.len();

        // Per-candidate distances in each space.
        let phi_d: Vec<f64> = cand.iter().map(|&b| dist2(&phi0, dim, q, b)).collect();
        let raw_d: Vec<f64> = cand.iter().map(|&b| dist2(&cont, dc, q, b)).collect();

        // Value gap of each candidate as a comp (level-adjusted, in log space).
        let val_gap: Vec<f64> = cand
            .iter()
            .map(|&b| {
                let implied = raw.log_value[b] + lvl(raw.year[q]) - lvl(raw.year[b]);
                (implied - raw.log_value[q]).abs()
            })
            .collect();

        // Rank orders for each method (ascending distance; random = shuffle).
        let order = |keys: &[f64]| {
            let mut o: Vec<usize> = (0..cand.len()).collect();
            o.sort_by(|&a, &b| keys[a].total_cmp(&keys[b]));
            o
        };
        let mut rnd: Vec<usize> = (0..cand.len()).collect();
        for i in (1..rnd.len()).rev() {
            rnd.swap(i, rng.below(i + 1));
        }
        let orders = [order(&phi_d), order(&raw_d), order(&sp_d2), rnd];

        // For each metric's top-k: predict value (utility) and measure how well
        // the neighbours match the query on *non-value* attributes (coherence).
        let kf = args.k as f64;
        for (mi, ord) in orders.iter().enumerate() {
            let (mut pred, mut zc, mut nc, mut age_s, mut lot_s) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for &ci in ord.iter().take(args.k) {
                let b = cand[ci];
                pred += raw.log_value[b] + lvl(raw.year[q]) - lvl(raw.year[b]);
                zc += (raw.zoning[b] == raw.zoning[q]) as i32 as f64;
                nc += (raw.nbhd[b] == raw.nbhd[q]) as i32 as f64;
                age_s += raw.cont[0][b]; // CONT_COLS[0] = age
                lot_s += raw.cont[1][b]; // CONT_COLS[1] = log_lot_size
            }
            abs_err[mi] += (pred / kf - raw.log_value[q]).abs();
            z_match[mi] += zc / kf;
            nb_match[mi] += nc / kf;
            age_ae[mi] += (age_s / kf - raw.cont[0][q]).abs();
            lot_ae[mi] += (lot_s / kf - raw.cont[1][q]).abs();
        }

        // Per-query Spearman( distance , value gap ) for the ordered metrics.
        let m = cand.len().min(SPEARMAN_CAP);
        let pick: Vec<usize> = (0..cand.len()).step_by((cand.len() / m).max(1)).collect();
        let sub = |v: &[f64]| pick.iter().map(|&i| v[i]).collect::<Vec<_>>();
        let vg = sub(&val_gap);
        rho_sum[0] += spearman(&sub(&phi_d), &vg);
        rho_sum[1] += spearman(&sub(&raw_d), &vg);
        rho_sum[2] += spearman(&sub(&sp_d2), &vg);

        // Cross-member stability: Jaccard of top-k φ-neighbour sets (m0 vs m1).
        if let Some(phi1) = &phi1 {
            let topk = |m: &[f32]| -> HashSet<usize> {
                let d: Vec<f64> = cand.iter().map(|&b| dist2(m, dim, q, b)).collect();
                order(&d).into_iter().take(args.k).map(|ci| cand[ci]).collect()
            };
            let (s0, s1) = (topk(&phi0), topk(phi1));
            let inter = s0.intersection(&s1).count() as f64;
            let union = s0.union(&s1).count() as f64;
            jaccard_sum += inter / union;
            jaccard_n += 1;
        }
    }

    if used == 0 {
        bail!("no queries had >= k comparables within {} km", args.radius_km);
    }

    println!(
        "\nevaluated {used} queries (k={}, radius={} km), {skipped} skipped; avg {} comps/query\n",
        args.k,
        args.radius_km,
        cand_total / used
    );
    println!(
        "  comp-valuation quality (lower MAE = better space):\n  {:<9} {:>10} {:>10} {:>10}",
        "metric", "MAE(log)", "~typ.err%", "rank-rho"
    );
    for (mi, name) in methods.iter().enumerate() {
        let mae = abs_err[mi] / used as f64;
        let rho = if mi < 3 {
            format!("{:>10.3}", rho_sum[mi] / used as f64)
        } else {
            format!("{:>10}", "-")
        };
        println!(
            "  {name:<9} {:>10.4} {:>9.1}% {rho}",
            mae,
            (mae.exp() - 1.0) * 100.0
        );
    }

    // Non-value attribute coherence: do the neighbours share the query's *kind*
    // (zoning/neighbourhood) and size/age, not just its value? A value-collapsed
    // space scores poorly here; richness (e.g. trend heads) should help.
    let u = used as f64;
    println!(
        "\n  non-value attribute coherence of top-{} neighbours\n  (zoning/nbhd: share rate, higher better; age/lot: MAE, lower better)\n  {:<9} {:>9} {:>9} {:>9} {:>9}",
        args.k, "metric", "zoning✓", "nbhd✓", "age|Δ|", "lot|Δ|"
    );
    for (mi, name) in methods.iter().enumerate() {
        println!(
            "  {name:<9} {:>9.3} {:>9.3} {:>9.2} {:>9.3}",
            z_match[mi] / u,
            nb_match[mi] / u,
            age_ae[mi] / u,
            lot_ae[mi] / u
        );
    }
    if jaccard_n > 0 {
        println!(
            "\n  cross-member stability (top-{} φ neighbours, m0 vs m1):\n  mean Jaccard {:.3}  (1 = identical comp sets, 0 = disjoint)",
            args.k,
            jaccard_sum / jaccard_n as f64
        );
    }
    Ok(())
}
