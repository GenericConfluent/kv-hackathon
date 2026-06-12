//! Inference / comparables stage.
//!
//! Loads the trained tower(s), scores every property to its intrinsic log-value
//! `g`, and recovers the per-year price level `level(t) = mean(log_value - g)`
//! (the model has no year input, so `g` is inflation-free and the level is the
//! residual). To value a query property it pulls spatial neighbours, ranks them
//! by distance in the embedding space φ (comp quality), and aggregates an
//! implied value from each comp:
//!
//!   log v_query ≈ log v_B + (g_query - g_B) + (level(t_query) - level(t_B))
//!
//! i.e. take the comp's known value, shift by the intrinsic log-ratio, and
//! correct for inflation between the comp's year and the target year.
//!
//! With a deep ensemble we report two distinct uncertainties: member
//! disagreement (epistemic) and the spread across comparables (comp spread),
//! plus the comp-count support — so confident agreement in a data-sparse region
//! is not mistaken for a trustworthy estimate.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use tch::{
    Device, Kind, Tensor,
    nn::{self},
};

use crate::features::{self, FeatureSpec, RawData, Tensors};
use crate::model::Tower;

const EARTH_R_M: f64 = 6_371_000.0;
const RECENCY_SCALE_YEARS: f64 = 3.0;

/// Output rendering for `infer`. JSON is for pipeline consumers; plaintext is
/// the human report.
#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum OutputFormat {
    Plaintext,
    Json,
}

pub struct Args {
    pub weights: PathBuf,
    pub input: PathBuf,
    /// Query by account number, or...
    pub account: Option<String>,
    /// ...by street address (resolved to an account).
    pub address: Option<String>,
    pub year: Option<i32>,
    pub k: usize,
    pub radius_km: f64,
    /// Optional path to dump query + comps as GeoJSON (for the Mapbox overlay).
    pub geojson: Option<PathBuf>,
    /// Output format: human plaintext (default) or machine-readable JSON.
    pub format: OutputFormat,
}

/// A selected comparable: row, year, distance (km), φ-distance, weight.
struct Comp {
    row: usize,
    year: i32,
    dist_km: f64,
    phi_d: f64,
    weight: f64,
}

/// A loaded ensemble: VarStores kept alive alongside their models.
pub(crate) struct Ensemble {
    /// Held only to keep each member's weights alive for as long as its model.
    #[allow(dead_code)]
    pub stores: Vec<nn::VarStore>,
    pub models: Vec<Tower>,
}

pub(crate) fn load_ensemble(base: &Path, spec: &FeatureSpec, device: Device) -> Result<Ensemble> {
    let mut stores = Vec::new();
    let mut models = Vec::new();
    for p in discover_members(base) {
        let mut vs = nn::VarStore::new(device);
        let model = Tower::new(&vs.root(), spec);
        // `load_partial` so weights trained before the trend head still load (the
        // trend head is training-only and unused at inference).
        vs.load_partial(&p)?;
        stores.push(vs);
        models.push(model);
    }
    Ok(Ensemble { stores, models })
}

/// Ensemble-mean intrinsic log-value `g` for every row.
pub(crate) fn ensemble_g(e: &Ensemble, t: &Tensors, n: usize, device: Device) -> Vec<f64> {
    let gm: Vec<Vec<f64>> = e
        .models
        .iter()
        .map(|m| score_all(m, t, n, device))
        .collect();
    (0..n)
        .map(|i| gm.iter().map(|g| g[i]).sum::<f64>() / gm.len() as f64)
        .collect()
}

/// Discover ensemble member weight files, or fall back to a single file.
pub(crate) fn discover_members(base: &Path) -> Vec<PathBuf> {
    if features::member_path(base, 0).exists() {
        let mut v = Vec::new();
        let mut m = 0;
        loop {
            let p = features::member_path(base, m);
            if p.exists() {
                v.push(p);
                m += 1;
            } else {
                break;
            }
        }
        v
    } else {
        vec![base.to_path_buf()]
    }
}

/// Score every row to its intrinsic log-value `g`, batched on the GPU.
pub(crate) fn score_all(model: &Tower, t: &Tensors, n: usize, device: Device) -> Vec<f64> {
    let bs = 16384i64;
    let mut g = Vec::with_capacity(n);
    tch::no_grad(|| {
        let mut start = 0i64;
        while start < n as i64 {
            let end = (start + bs).min(n as i64);
            let idx = Tensor::arange_start(start, end, (Kind::Int64, device));
            let s = model.score(
                &t.cont.index_select(0, &idx),
                &t.fourier.index_select(0, &idx),
                &t.zoning.index_select(0, &idx),
                &t.nbhd.index_select(0, &idx),
                &t.h3.index_select(0, &idx),
                false,
            );
            let host: Vec<f32> = Vec::try_from(s.to_device(Device::Cpu)).unwrap();
            g.extend(host.into_iter().map(|v| v as f64));
            start = end;
        }
    });
    g
}

/// Per-year price level relative to the earliest year (= 0).
pub(crate) fn price_level(year: &[i32], log_value: &[f64], g: &[f64]) -> HashMap<i32, f64> {
    let mut sum: HashMap<i32, (f64, f64)> = HashMap::new();
    for i in 0..year.len() {
        let e = sum.entry(year[i]).or_insert((0.0, 0.0));
        e.0 += log_value[i] - g[i];
        e.1 += 1.0;
    }
    let mut level: HashMap<i32, f64> = sum.iter().map(|(&y, &(s, c))| (y, s / c)).collect();
    let base = level
        .keys()
        .copied()
        .min()
        .map(|y| level[&y])
        .unwrap_or(0.0);
    for v in level.values_mut() {
        *v -= base;
    }
    level
}

/// φ embeddings for a set of rows, returned as a flat `[m * phi_dim]` host vec.
pub(crate) fn embed(model: &Tower, t: &Tensors, idx: &[i64], device: Device) -> (Vec<f32>, usize) {
    let idx_t = Tensor::from_slice(idx).to_device(device);
    let phi = tch::no_grad(|| {
        model.phi(
            &t.cont.index_select(0, &idx_t),
            &t.fourier.index_select(0, &idx_t),
            &t.zoning.index_select(0, &idx_t),
            &t.nbhd.index_select(0, &idx_t),
            &t.h3.index_select(0, &idx_t),
            false,
        )
    });
    let dim = phi.size()[1] as usize;
    let host: Vec<f32> = Vec::try_from(phi.reshape([-1]).to_device(Device::Cpu)).unwrap();
    (host, dim)
}

/// Weighted (mean, std) of a set of (value, weight) samples.
fn weighted_stats(samples: &[(f64, f64)]) -> (f64, f64) {
    let wsum: f64 = samples.iter().map(|s| s.1).sum();
    let mean: f64 = samples.iter().map(|s| s.0 * s.1).sum::<f64>() / wsum;
    let var: f64 = samples
        .iter()
        .map(|s| s.1 * (s.0 - mean).powi(2))
        .sum::<f64>()
        / wsum;
    (mean, var.sqrt())
}

/// Resolve the query to an account number, from `--account` or `--address`.
fn resolve_account(raw: &RawData, args: &Args) -> Result<String> {
    if let Some(acc) = &args.account {
        return Ok(acc.clone());
    }
    let Some(addr) = &args.address else {
        bail!("provide an account number or --address");
    };
    let key = features::normalize_address(addr);
    let mut accounts: Vec<&String> = (0..raw.n)
        .filter(|&i| raw.address[i] == key)
        .map(|i| &raw.account[i])
        .collect();
    accounts.sort();
    accounts.dedup();
    match accounts.as_slice() {
        [] => bail!("address {key:?} not found (try the form '10821 150 STREET NW')"),
        [acc] => {
            eprintln!("resolved address {key:?} -> account {acc}");
            Ok((*acc).clone())
        }
        many => {
            eprintln!(
                "address {key:?} matches {} accounts; using {}",
                many.len(),
                many[0]
            );
            Ok(many[0].clone())
        }
    }
}

pub fn run(args: &Args) -> Result<()> {
    let quiet = args.format == OutputFormat::Json; // keep stdout pure JSON
    let device = Device::cuda_if_available();
    let spec = FeatureSpec::load(&args.weights.with_extension("spec.json"))?;

    let raw = RawData::from_parquet(&args.input)?;
    let account = resolve_account(&raw, args)?;
    let t = features::build_tensors(&raw, &spec, device);

    // Load every ensemble member (each into its own VarStore).
    let ens = load_ensemble(&args.weights, &spec, device)?;
    let models = &ens.models;
    if !quiet {
        println!("loaded {} ensemble member(s)", models.len());
    }

    // Per-member g and price level, plus an ensemble-mean g.
    // g is identified up to one global additive constant per member, which
    // cancels in every difference used below, so averaging g is well-defined.
    let g_m: Vec<Vec<f64>> = models
        .iter()
        .map(|m| score_all(m, &t, raw.n, device))
        .collect();
    let level_m: Vec<HashMap<i32, f64>> = g_m
        .iter()
        .map(|g| price_level(&raw.year, &raw.log_value, g))
        .collect();
    let g_ens: Vec<f64> = (0..raw.n)
        .map(|i| g_m.iter().map(|g| g[i]).sum::<f64>() / g_m.len() as f64)
        .collect();
    let level_ens = price_level(&raw.year, &raw.log_value, &g_ens);

    if !quiet {
        print_level_index(&level_ens);
    }

    // Resolve the query row.
    let mut own: Vec<usize> = (0..raw.n).filter(|&i| raw.account[i] == account).collect();
    if own.is_empty() {
        bail!("account {account} not found in {}", args.input.display());
    }
    let q = match args.year {
        Some(y) => *own
            .iter()
            .find(|&&i| raw.year[i] == y)
            .ok_or_else(|| anyhow::anyhow!("account {account} has no record for year {y}"))?,
        None => {
            own.sort_by_key(|&i| raw.year[i]);
            *own.last().unwrap()
        }
    };
    let t_q = raw.year[q];

    // Spatial prefilter: other accounts within radius (local equirectangular).
    let lat0 = (spec.lat_min + spec.lat_max) / 2.0;
    let mx = EARTH_R_M * lat0.to_radians().cos();
    let proj = |lat: f64, lon: f64| {
        (
            mx * (lon - spec.lon_min).to_radians(),
            EARTH_R_M * (lat - lat0).to_radians(),
        )
    };
    let (qx, qy) = proj(raw.lat[q], raw.lon[q]);
    let r_m = args.radius_km * 1000.0;
    let mut cand = Vec::new();
    let mut cand_dist_km = Vec::new();
    for i in 0..raw.n {
        if raw.account[i] == account {
            continue;
        }
        let (x, y) = proj(raw.lat[i], raw.lon[i]);
        let d = ((x - qx).powi(2) + (y - qy).powi(2)).sqrt();
        if d <= r_m {
            cand.push(i);
            cand_dist_km.push(d / 1000.0);
        }
    }
    let support = cand.len();
    if cand.is_empty() {
        bail!("no comparables within {} km", args.radius_km);
    }

    // Rank candidates by distance in the (member-0) embedding space φ.
    let mut idx = vec![q as i64];
    idx.extend(cand.iter().map(|&i| i as i64));
    let (phi, dim) = embed(&models[0], &t, &idx, device);
    let phi_q = &phi[0..dim];
    let mut scored: Vec<(usize, f64, f64)> = cand
        .iter()
        .enumerate()
        .map(|(ci, &row)| {
            let off = (ci + 1) * dim;
            let d2: f64 = (0..dim)
                .map(|d| (phi[off + d] - phi_q[d]) as f64)
                .map(|d| d * d)
                .sum();
            (row, d2, cand_dist_km[ci])
        })
        .collect();
    scored.sort_by(|a, b| a.1.total_cmp(&b.1));
    scored.truncate(args.k);

    // Shared comp weights (embedding similarity x recency).
    let tau = (scored.iter().map(|s| s.1).sum::<f64>() / scored.len() as f64).max(1e-6);
    let comps: Vec<Comp> = scored
        .iter()
        .map(|&(row, d2, dist_km)| {
            let year = raw.year[row];
            let sim = (-d2 / tau).exp();
            let rec = (-(t_q - year).abs() as f64 / RECENCY_SCALE_YEARS).exp();
            Comp {
                row,
                year,
                dist_km,
                phi_d: d2.sqrt(),
                weight: sim * rec,
            }
        })
        .collect();

    // Per-member point estimate (epistemic spread) over the same comp set.
    let implied = |g: &[f64], level: &HashMap<i32, f64>, c: &Comp| {
        raw.log_value[c.row]
            + (g[q] - g[c.row])
            + (level[&t_q] - level.get(&c.year).copied().unwrap_or(0.0))
    };
    let member_pts: Vec<f64> = (0..models.len())
        .map(|mi| {
            let s: Vec<(f64, f64)> = comps
                .iter()
                .map(|c| (implied(&g_m[mi], &level_m[mi], c), c.weight))
                .collect();
            weighted_stats(&s).0
        })
        .collect();
    let epi_mean = member_pts.iter().sum::<f64>() / member_pts.len() as f64;
    let epi_std = (member_pts
        .iter()
        .map(|p| (p - epi_mean).powi(2))
        .sum::<f64>()
        / member_pts.len() as f64)
        .sqrt();

    // Ensemble estimate + comp spread (from the mean g).
    let ens_samples: Vec<(f64, f64)> = comps
        .iter()
        .map(|c| (implied(&g_ens, &level_ens, c), c.weight))
        .collect();
    let (point, comp_std) = weighted_stats(&ens_samples);

    let report = Report {
        q,
        t_q,
        point,
        comp_std,
        epi_std,
        support,
        n_members: models.len(),
    };
    match args.format {
        OutputFormat::Plaintext => print_report(&raw, &g_ens, &comps, &ens_samples, &report),
        OutputFormat::Json => print_json(&raw, &g_ens, &comps, &ens_samples, &report),
    }

    if let Some(path) = &args.geojson {
        write_geojson(path, &raw, q, t_q, point.exp(), &comps, &ens_samples)?;
        if !quiet {
            println!("\nwrote comps GeoJSON -> {}", path.display());
        }
    }
    Ok(())
}

/// Dump the query + comparables as GeoJSON points (for the Mapbox overlay).
fn write_geojson(
    path: &Path,
    raw: &RawData,
    q: usize,
    t_q: i32,
    estimate: f64,
    comps: &[Comp],
    ens_samples: &[(f64, f64)],
) -> Result<()> {
    use serde_json::json;
    let mut features = vec![json!({
        "type": "Feature",
        "geometry": { "type": "Point", "coordinates": [raw.lon[q], raw.lat[q]] },
        "properties": {
            "role": "query",
            "address": raw.address[q],
            "neighbourhood": raw.nbhd[q],
            "year": t_q,
            "assessed_value": raw.log_value[q].exp().round(),
            "estimate": estimate.round(),
        }
    })];
    for (c, s) in comps.iter().zip(ens_samples) {
        features.push(json!({
            "type": "Feature",
            "geometry": { "type": "Point", "coordinates": [raw.lon[c.row], raw.lat[c.row]] },
            "properties": {
                "role": "comp",
                "address": raw.address[c.row],
                "year": c.year,
                "dist_km": (c.dist_km * 1000.0).round() / 1000.0,
                "value": raw.log_value[c.row].exp().round(),
                "implied": s.0.exp().round(),
                "weight": (c.weight * 1000.0).round() / 1000.0,
            }
        }));
    }
    let fc = json!({ "type": "FeatureCollection", "features": features });
    std::fs::write(path, serde_json::to_string_pretty(&fc)?)?;
    Ok(())
}

fn print_level_index(level: &HashMap<i32, f64>) {
    let mut years: Vec<_> = level.keys().copied().collect();
    years.sort();
    println!(
        "\nprice level index (relative to {}, multiplicative):",
        years[0]
    );
    for y in years {
        let l = level[&y];
        println!("  {y}: {:+.3} log  (x{:.3})", l, l.exp());
    }
}

/// Everything the renderers need beyond the per-row data.
struct Report {
    q: usize,
    t_q: i32,
    point: f64,
    comp_std: f64,
    epi_std: f64,
    support: usize,
    n_members: usize,
}

fn print_report(
    raw: &RawData,
    g_ens: &[f64],
    comps: &[Comp],
    ens_samples: &[(f64, f64)],
    r: &Report,
) {
    let (q, t_q) = (r.q, r.t_q);
    println!(
        "\nquery: account {} ({}), {} | {}",
        raw.account[q], t_q, raw.address[q], raw.nbhd[q]
    );
    println!(
        "  assessed value {:.0}  | intrinsic g {:+.3}",
        raw.log_value[q].exp(),
        g_ens[q]
    );

    println!("\ntop comparables (ranked by embedding distance):");
    println!(
        "  {:<24} {:>4} {:>7} {:>7} {:>12} {:>12} {:>7}",
        "address", "yr", "dist_km", "phi_d", "value", "implied", "weight"
    );
    for (c, s) in comps.iter().zip(ens_samples) {
        let addr = &raw.address[c.row];
        let addr = if addr.len() > 24 { &addr[..24] } else { addr };
        println!(
            "  {:<24} {:>4} {:>7.2} {:>7.3} {:>12.0} {:>12.0} {:>7.3}",
            addr,
            c.year,
            c.dist_km,
            c.phi_d,
            raw.log_value[c.row].exp(),
            s.0.exp(),
            c.weight
        );
    }

    let est = r.point.exp();
    let actual = raw.log_value[q].exp();
    let total_sig = (r.comp_std.powi(2) + r.epi_std.powi(2)).sqrt();
    println!("\nestimated value @ {t_q}: {est:.0}");
    println!(
        "  total  ~1σ {:.0} .. {:.0}  (x{:.3})",
        (r.point - total_sig).exp(),
        (r.point + total_sig).exp(),
        total_sig.exp()
    );
    println!(
        "    comp spread   ~1σ {:.0} .. {:.0}  (x{:.3})",
        (r.point - r.comp_std).exp(),
        (r.point + r.comp_std).exp(),
        r.comp_std.exp()
    );
    if r.n_members > 1 {
        println!(
            "    member spread ~1σ {:.0} .. {:.0}  (x{:.3}, {} members)",
            (r.point - r.epi_std).exp(),
            (r.point + r.epi_std).exp(),
            r.epi_std.exp(),
            r.n_members
        );
    }
    println!("  support: {} comps within radius", r.support);
    println!(
        "actual assessed value: {actual:.0}  | ratio est/actual {:.3}  ({:+.1}%)",
        est / actual,
        (est / actual - 1.0) * 100.0
    );
}

/// Machine-readable JSON for pipeline consumers (pure JSON on stdout).
fn print_json(
    raw: &RawData,
    g_ens: &[f64],
    comps: &[Comp],
    ens_samples: &[(f64, f64)],
    r: &Report,
) {
    use serde_json::json;
    let (q, t_q) = (r.q, r.t_q);
    let round = |x: f64| (x * 1000.0).round() / 1000.0;
    let est = r.point.exp();
    let actual = raw.log_value[q].exp();

    let comparables: Vec<_> = comps
        .iter()
        .zip(ens_samples)
        .map(|(c, s)| {
            json!({
                "account": raw.account[c.row],
                "address": raw.address[c.row],
                "neighbourhood": raw.nbhd[c.row],
                "year": c.year,
                "dist_km": round(c.dist_km),
                "phi_dist": round(c.phi_d),
                "assessed_value": raw.log_value[c.row].exp().round(),
                "implied_value": s.0.exp().round(),
                "weight": round(c.weight),
            })
        })
        .collect();

    // Total predictive 1σ: comp disagreement (aleatoric) and ensemble
    // disagreement (epistemic) combined in quadrature, as a log-space sigma and
    // explicit value bounds.
    let total_sig = (r.comp_std.powi(2) + r.epi_std.powi(2)).sqrt();
    let out = json!({
        "query": {
            "account": raw.account[q],
            "address": raw.address[q],
            "neighbourhood": raw.nbhd[q],
            "year": t_q,
            "assessed_value": actual.round(),
            "intrinsic_g": round(g_ens[q]),
        },
        "estimate": {
            "value": est.round(),
            "log_value": r.point,
            "value_low": (r.point - total_sig).exp().round(),
            "value_high": (r.point + total_sig).exp().round(),
            "support": r.support,
            "n_members": r.n_members,
            "uncertainty": {
                "total_sigma_log": round(total_sig),
                "total_factor": round(total_sig.exp()),
                "comp_sigma_log": round(r.comp_std),       // aleatoric: comp disagreement
                "comp_factor": round(r.comp_std.exp()),
                "member_sigma_log": round(r.epi_std),       // epistemic: ensemble disagreement
                "member_factor": round(r.epi_std.exp()),
            },
        },
        "comparables": comparables,
        "actual": {
            "assessed_value": actual.round(),
            "ratio_est_actual": round(est / actual),
        }
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
