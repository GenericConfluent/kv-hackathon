//! Training stage: within-year pairwise log-ratio regression on the Siamese
//! tower. For a pair (A, B) drawn from the same assessment year the price level
//! cancels, so the target `log_value[A] - log_value[B]` is inflation-free and
//! the model learns an intrinsic per-property log-value `g`.
//!
//! With `--members K > 1` this trains a deep ensemble: each member gets a
//! distinct weight-init seed and a bootstrap resample of the training rows
//! (bagging), so member disagreement at inference estimates epistemic
//! uncertainty. Members share one `FeatureSpec`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;
use tch::{
    Device, Kind, Reduction, Tensor,
    nn::{self, OptimizerConfig},
};

use crate::features::{self, FeatureSpec, RawData, Tensors};
use crate::model::Tower;

/// Auxiliary objectives that shape φ beyond the primary value loss.
#[derive(Clone, Copy)]
pub struct RegCfg {
    /// Temporal consistency: same property across years → same φ.
    pub tc_weight: f64,
    /// Trend head: predict per-property dynamics (appreciation, volatility) from
    /// φ, injecting gradient into its off-value directions to enrich the space.
    pub trend_weight: f64,
}

/// Minimal xorshift64 RNG — avoids a dependency for index sampling.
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

/// Row indices grouped by assessment year (within one split / resample).
fn year_pools(indices: &[i64], year: &[i32]) -> HashMap<i32, Vec<i64>> {
    let mut pools: HashMap<i32, Vec<i64>> = HashMap::new();
    for &i in indices {
        pools.entry(year[i as usize]).or_default().push(i);
    }
    pools
}

/// Bootstrap resample (with replacement) of the same size — the bagging step.
fn bootstrap(idx: &[i64], rng: &mut Rng) -> Vec<i64> {
    (0..idx.len()).map(|_| idx[rng.below(idx.len())]).collect()
}

/// Group training rows by account, keeping only accounts observed in >= 2 years.
/// Each group is the set of row indices for one property across time — the pairs
/// used by the temporal-consistency term.
fn account_year_groups(idx: &[i64], account: &[String]) -> Vec<Vec<i64>> {
    let mut map: HashMap<&str, Vec<i64>> = HashMap::new();
    for &i in idx {
        map.entry(account[i as usize].as_str()).or_default().push(i);
    }
    map.into_values().filter(|v| v.len() >= 2).collect()
}

/// Sample `bs` (A, B) pairs that are the *same property in different years*.
fn sample_tc_pairs(rng: &mut Rng, groups: &[Vec<i64>], bs: usize) -> (Tensor, Tensor) {
    let mut a = Vec::with_capacity(bs);
    let mut b = Vec::with_capacity(bs);
    for _ in 0..bs {
        let g = &groups[rng.below(groups.len())];
        let i = rng.below(g.len());
        let mut j = rng.below(g.len());
        while j == i {
            j = rng.below(g.len());
        }
        a.push(g[i]);
        b.push(g[j]);
    }
    (Tensor::from_slice(&a), Tensor::from_slice(&b))
}

/// Sample `bs` random training rows (a generic minibatch for the trend head).
fn sample_rows(rng: &mut Rng, idx: &[i64], bs: usize) -> Tensor {
    let v: Vec<i64> = (0..bs).map(|_| idx[rng.below(idx.len())]).collect();
    Tensor::from_slice(&v)
}

/// Per-property trend targets, standardized, plus a validity mask. Shapes `[N, 2]`:
/// column 0 = idiosyncratic annual appreciation (year-over-year log-value change
/// minus that year's cross-sectional mean, so the market level cancels), column 1
/// = per-account volatility of those changes. Means/stds are fit on `train_mask`
/// rows only; rows without a prior year (appreciation) or with < 2 changes
/// (volatility) are masked out so they contribute no loss.
fn trend_targets(raw: &RawData, train_mask: &[bool]) -> (Tensor, Tensor) {
    let n = raw.n;
    let mut appr = vec![0f64; n];
    let mut appr_ok = vec![false; n];

    // Per-account chronological year-over-year appreciation.
    let mut by_acct: HashMap<&str, Vec<usize>> = HashMap::new();
    for i in 0..n {
        by_acct.entry(raw.account[i].as_str()).or_default().push(i);
    }
    let mut acct_changes: HashMap<&str, Vec<f64>> = HashMap::new();
    for (acct, rows) in &mut by_acct {
        rows.sort_by_key(|&i| raw.year[i]);
        for w in rows.windows(2) {
            let (p, c) = (w[0], w[1]);
            let dy = (raw.year[c] - raw.year[p]).max(1) as f64;
            let rate = (raw.log_value[c] - raw.log_value[p]) / dy;
            appr[c] = rate;
            appr_ok[c] = true;
            acct_changes.entry(acct).or_default().push(rate);
        }
    }

    // Detrend appreciation by the (train-only) cross-sectional mean for its year.
    let mut year_sum: HashMap<i32, (f64, f64)> = HashMap::new();
    for i in 0..n {
        if appr_ok[i] && train_mask[i] {
            let e = year_sum.entry(raw.year[i]).or_insert((0.0, 0.0));
            e.0 += appr[i];
            e.1 += 1.0;
        }
    }
    for i in 0..n {
        if appr_ok[i] {
            if let Some(&(s, c)) = year_sum.get(&raw.year[i]) {
                appr[i] -= s / c.max(1.0);
            }
        }
    }

    // Per-account volatility (std of its changes), broadcast to all its rows.
    let mut vol = vec![0f64; n];
    let mut vol_ok = vec![false; n];
    for (acct, changes) in &acct_changes {
        if changes.len() < 2 {
            continue;
        }
        let m = changes.iter().sum::<f64>() / changes.len() as f64;
        let var = changes.iter().map(|c| (c - m).powi(2)).sum::<f64>() / changes.len() as f64;
        let sd = var.sqrt();
        for &i in &by_acct[acct] {
            vol[i] = sd;
            vol_ok[i] = true;
        }
    }

    // Standardize each target column on the train-valid rows.
    let standardize = |v: &mut [f64], ok: &[bool]| {
        let (mut s, mut c) = (0.0f64, 0.0f64);
        for i in 0..n {
            if ok[i] && train_mask[i] {
                s += v[i];
                c += 1.0;
            }
        }
        let mean = s / c.max(1.0);
        let mut var = 0.0;
        for i in 0..n {
            if ok[i] && train_mask[i] {
                var += (v[i] - mean).powi(2);
            }
        }
        let std = (var / c.max(1.0)).sqrt().max(1e-6);
        for x in v.iter_mut() {
            *x = (*x - mean) / std;
        }
    };
    standardize(&mut appr, &appr_ok);
    standardize(&mut vol, &vol_ok);

    // Interleave into [N, 2] target and mask tensors.
    let mut tgt = vec![0f32; n * 2];
    let mut msk = vec![0f32; n * 2];
    for i in 0..n {
        tgt[i * 2] = appr[i] as f32;
        tgt[i * 2 + 1] = vol[i] as f32;
        msk[i * 2] = appr_ok[i] as i32 as f32;
        msk[i * 2 + 1] = vol_ok[i] as i32 as f32;
    }
    (
        Tensor::from_slice(&tgt).reshape([n as i64, 2]),
        Tensor::from_slice(&msk).reshape([n as i64, 2]),
    )
}

/// Trend-head prediction for an index batch (training mode, grad on).
fn forward_trend(model: &Tower, t: &Tensors, idx: &Tensor) -> Tensor {
    model.trend(
        &t.cont.index_select(0, idx),
        &t.fourier.index_select(0, idx),
        &t.zoning.index_select(0, idx),
        &t.nbhd.index_select(0, idx),
        &t.h3.index_select(0, idx),
        true,
    )
}

/// Embedding φ for an index batch (training mode, grad on).
fn forward_phi(model: &Tower, t: &Tensors, idx: &Tensor) -> Tensor {
    model.phi(
        &t.cont.index_select(0, idx),
        &t.fourier.index_select(0, idx),
        &t.zoning.index_select(0, idx),
        &t.nbhd.index_select(0, idx),
        &t.h3.index_select(0, idx),
        true,
    )
}

/// Sample `bs` within-year (A, B) index pairs.
fn sample_pairs(
    rng: &mut Rng,
    pool_idx: &[i64],
    year: &[i32],
    pools: &HashMap<i32, Vec<i64>>,
    bs: usize,
) -> (Tensor, Tensor) {
    let mut a = Vec::with_capacity(bs);
    let mut b = Vec::with_capacity(bs);
    for _ in 0..bs {
        let ai = pool_idx[rng.below(pool_idx.len())];
        let pool = &pools[&year[ai as usize]];
        a.push(ai);
        b.push(pool[rng.below(pool.len())]);
    }
    (Tensor::from_slice(&a), Tensor::from_slice(&b))
}

/// `g(A) - g(B)` and the matching target for an index-pair batch.
fn forward_pairs(
    model: &Tower,
    t: &Tensors,
    a: &Tensor,
    b: &Tensor,
    device: Device,
    train: bool,
) -> (Tensor, Tensor) {
    let a = a.to_device(device);
    let b = b.to_device(device);
    let g = |idx: &Tensor| {
        model.score(
            &t.cont.index_select(0, idx),
            &t.fourier.index_select(0, idx),
            &t.zoning.index_select(0, idx),
            &t.nbhd.index_select(0, idx),
            &t.h3.index_select(0, idx),
            train,
        )
    };
    let pred = g(&a) - g(&b);
    let target = t.log_value.index_select(0, &a) - t.log_value.index_select(0, &b);
    (pred, target)
}

#[allow(clippy::too_many_arguments)]
fn train_member(
    label: &str,
    spec: &FeatureSpec,
    t: &Tensors,
    year: &[i32],
    train_idx: &[i64],
    train_pools: &HashMap<i32, Vec<i64>>,
    val_idx: &[i64],
    val_pools: &HashMap<i32, Vec<i64>>,
    tc_groups: &[Vec<i64>],
    trend_tgt: &Tensor,
    trend_mask: &Tensor,
    reg: RegCfg,
    epochs: usize,
    batch_size: usize,
    lr: f64,
    device: Device,
    seed: u64,
) -> Result<nn::VarStore> {
    tch::manual_seed(seed as i64); // weight init diversity across members
    let vs = nn::VarStore::new(device);
    let model = Tower::new(&vs.root(), spec);
    let mut opt = nn::Adam::default().build(&vs, lr)?;

    let steps = train_idx.len() / batch_size;
    let val_steps = (val_idx.len() / batch_size).max(1).min(50);
    let tc_on = reg.tc_weight > 0.0 && !tc_groups.is_empty();
    let trend_on = reg.trend_weight > 0.0;
    let mut rng = Rng(seed ^ 0xD1B5_4A32_D192_ED03);

    for epoch in 1..=epochs {
        let mut train_sse = 0.0;
        let (mut tc_sse, mut trend_sse) = (0.0, 0.0);
        for _ in 0..steps {
            let (a, b) = sample_pairs(&mut rng, train_idx, year, train_pools, batch_size);
            let (pred, target) = forward_pairs(&model, t, &a, &b, device, true);
            let value_loss = pred.mse_loss(&target, Reduction::Mean);
            train_sse += value_loss.double_value(&[]);
            let mut loss = value_loss;
            // Temporal consistency: same property across years should map to the
            // same embedding φ — only its value level changes.
            if tc_on {
                let (ta, tb) = sample_tc_pairs(&mut rng, tc_groups, batch_size);
                let (ta, tb) = (ta.to_device(device), tb.to_device(device));
                let tc = (forward_phi(&model, t, &ta) - forward_phi(&model, t, &tb))
                    .square()
                    .mean(Kind::Float);
                tc_sse += tc.double_value(&[]);
                loss = loss + tc * reg.tc_weight;
            }
            // Trend head: predict per-property dynamics from φ (masked MSE over
            // valid rows), injecting gradient into φ's off-value directions.
            if trend_on {
                let rows = sample_rows(&mut rng, train_idx, batch_size).to_device(device);
                let pred = forward_trend(&model, t, &rows);
                let tgt = trend_tgt.index_select(0, &rows);
                let mask = trend_mask.index_select(0, &rows);
                let se = (pred - tgt).square() * &mask;
                let trend = se.sum(Kind::Float) / mask.sum(Kind::Float).clamp_min(1.0);
                trend_sse += trend.double_value(&[]);
                loss = loss + trend * reg.trend_weight;
            }
            opt.backward_step(&loss);
        }
        let mut val_sse = 0.0;
        tch::no_grad(|| {
            for _ in 0..val_steps {
                let (a, b) = sample_pairs(&mut rng, val_idx, year, val_pools, batch_size);
                let (pred, target) = forward_pairs(&model, t, &a, &b, device, false);
                val_sse += pred.mse_loss(&target, Reduction::Mean).double_value(&[]);
            }
        });
        let train_rmse = (train_sse / steps as f64).sqrt();
        let val_rmse = (val_sse / val_steps as f64).sqrt();
        let mut extra = String::new();
        if tc_on {
            extra += &format!("  tc {:.4}", (tc_sse / steps as f64).sqrt());
        }
        if trend_on {
            extra += &format!("  trend {:.4}", trend_sse / steps as f64);
        }
        println!(
            "  [{label}] epoch {epoch:>3}/{epochs}  train RMSE {train_rmse:.4}  val {val_rmse:.4}{extra}"
        );
    }
    Ok(vs)
}

pub fn run(
    input: &Path,
    output: &Path,
    epochs: usize,
    batch_size: usize,
    lr: f64,
    members: usize,
    reg: RegCfg,
) -> Result<()> {
    let device = Device::cuda_if_available();
    println!("device: {device:?}");

    println!("loading {}", input.display());
    let raw = RawData::from_parquet(input)?;

    let val_mask: Vec<bool> = raw
        .account
        .iter()
        .map(|a| features::account_is_val(a))
        .collect();
    let train_mask: Vec<bool> = val_mask.iter().map(|v| !v).collect();
    let train_idx: Vec<i64> = (0..raw.n)
        .filter(|&i| train_mask[i])
        .map(|i| i as i64)
        .collect();
    let val_idx: Vec<i64> = (0..raw.n)
        .filter(|&i| val_mask[i])
        .map(|i| i as i64)
        .collect();
    println!(
        "rows: {} (train {}, val {})",
        raw.n,
        train_idx.len(),
        val_idx.len()
    );

    let spec = features::fit_spec(&raw, &train_mask);
    println!(
        "vocab sizes: zoning {}, neighbourhood {}, h3 {}",
        spec.zoning_vocab.len(),
        spec.nbhd_vocab.len(),
        spec.h3_vocab.len()
    );
    let t = features::build_tensors(&raw, &spec, device);
    let val_pools = year_pools(&val_idx, &raw.year);

    // Temporal-consistency pairs are built once over the full training split (not
    // bagged): same property across years, regardless of which member.
    let tc_groups = account_year_groups(&train_idx, &raw.account);
    if reg.tc_weight > 0.0 {
        let n_pairs: usize = tc_groups.iter().map(|g| g.len()).sum();
        println!(
            "temporal consistency: weight {}, {} multi-year accounts ({n_pairs} rows)",
            reg.tc_weight,
            tc_groups.len()
        );
    }
    // Auxiliary trend targets (appreciation, volatility), fit on the train split.
    let (trend_tgt, trend_mask) = trend_targets(&raw, &train_mask);
    let (trend_tgt, trend_mask) = (trend_tgt.to_device(device), trend_mask.to_device(device));
    if reg.trend_weight > 0.0 {
        let valid = trend_mask.sum(Kind::Float).double_value(&[]) as i64;
        println!(
            "trend heads: weight {}, {valid} valid targets (of {})",
            reg.trend_weight,
            raw.n * 2
        );
    }

    let spec_path = output.with_extension("spec.json");
    spec.save(&spec_path)?;

    println!(
        "training {members} member(s): {epochs} epochs x {} steps (batch {batch_size})",
        train_idx.len() / batch_size
    );
    let base_seed = 0x9E37_79B9_7F4A_7C15u64;
    for m in 0..members {
        let seed = base_seed.wrapping_add((m as u64).wrapping_mul(0x1000_0001));
        // Bag the training rows per member (single-member run uses all rows).
        let boot = if members > 1 {
            bootstrap(&train_idx, &mut Rng(seed ^ 0x5851_F42D_4C95_7F2D))
        } else {
            train_idx.clone()
        };
        let pools = year_pools(&boot, &raw.year);
        let label = format!("m{m}");
        let vs = train_member(
            &label, &spec, &t, &raw.year, &boot, &pools, &val_idx, &val_pools, &tc_groups,
            &trend_tgt, &trend_mask, reg, epochs, batch_size, lr, device, seed,
        )?;
        let path = if members > 1 {
            features::member_path(output, m)
        } else {
            output.to_path_buf()
        };
        vs.save(&path)?;
        println!("  saved {label} -> {}", path.display());
    }
    println!("saved feature spec -> {}", spec_path.display());
    Ok(())
}
