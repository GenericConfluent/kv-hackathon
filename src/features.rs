//! Feature engineering shared by training and inference.
//!
//! A [`FeatureSpec`] captures everything needed to turn a processed parquet row
//! into model inputs reproducibly: which continuous columns are used, their
//! log1p flags and standardization stats, the lat/lon bounding box for Fourier
//! encoding, and the categorical vocabularies. It is fit on the training split
//! and serialized alongside the weights so inference applies the identical
//! transform.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use polars::prelude::*;
use serde::{Deserialize, Serialize};
use tch::{Device, Kind, Tensor};

/// Continuous feature columns and whether to apply `log1p` before standardizing.
/// Order is load-bearing: stats in the spec are aligned to this list.
pub const CONT_COLS: &[(&str, bool)] = &[
    ("age", false),
    ("log_lot_size", false),
    ("garage", false),
    ("park_dist_m", false),
    ("park_count_1km", true),
    ("park_area_1km", true),
    ("crime_count_1km", true),
    ("crime_violent_1km", true),
    ("bylaw_count_1km", true),
    ("permit_count_3yr_1km", true),
    ("permit_value_3yr_1km", true),
];

/// Number of Fourier frequency bands for the coordinate encoding.
pub const FOURIER_L: i64 = 10;

/// Embedding cardinality reserves index 0 for unseen categories.
pub const UNK: i64 = 0;

#[derive(Serialize, Deserialize, Clone)]
pub struct FeatureSpec {
    pub cont_mean: Vec<f64>,
    pub cont_std: Vec<f64>,
    pub lat_min: f64,
    pub lat_max: f64,
    pub lon_min: f64,
    pub lon_max: f64,
    pub fourier_l: i64,
    /// Sorted known categories; model index = position + 1 (0 = unknown).
    pub zoning_vocab: Vec<String>,
    pub nbhd_vocab: Vec<String>,
    pub h3_vocab: Vec<u64>,
}

impl FeatureSpec {
    pub fn cont_dim(&self) -> i64 {
        CONT_COLS.len() as i64
    }
    /// raw lat,lon + (sin,cos) per band per axis.
    pub fn fourier_dim(&self) -> i64 {
        2 + 4 * self.fourier_l
    }
    pub fn n_zoning(&self) -> i64 {
        self.zoning_vocab.len() as i64 + 1
    }
    pub fn n_nbhd(&self) -> i64 {
        self.nbhd_vocab.len() as i64 + 1
    }
    pub fn n_h3(&self) -> i64 {
        self.h3_vocab.len() as i64 + 1
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json).with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    }
    pub fn load(path: &Path) -> Result<Self> {
        let json =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Ok(serde_json::from_str(&json)?)
    }
}

/// Raw columns pulled out of the parquet, before any transform.
pub struct RawData {
    pub n: usize,
    /// `[feature][row]`, aligned to [`CONT_COLS`].
    pub cont: Vec<Vec<f64>>,
    pub lat: Vec<f64>,
    pub lon: Vec<f64>,
    pub zoning: Vec<String>,
    pub nbhd: Vec<String>,
    pub h3: Vec<u64>,
    pub log_value: Vec<f64>,
    pub year: Vec<i32>,
    pub account: Vec<String>,
    pub address: Vec<String>,
}

fn f64_col(df: &DataFrame, name: &str) -> Result<Vec<f64>> {
    let s = df.column(name)?.cast(&DataType::Float64)?;
    Ok(s.f64()?.into_no_null_iter().collect())
}

fn str_col(df: &DataFrame, name: &str) -> Result<Vec<String>> {
    let ca = df.column(name)?.str()?;
    Ok((0..ca.len())
        .map(|i| ca.get(i).unwrap_or("").to_string())
        .collect())
}

impl RawData {
    pub fn from_parquet(path: &Path) -> Result<Self> {
        let df = LazyFrame::scan_parquet(
            PlRefPath::new(path.to_str().context("non-utf8 path")?),
            Default::default(),
        )?
        .collect()?;

        let mut cont = Vec::with_capacity(CONT_COLS.len());
        for (name, _) in CONT_COLS {
            cont.push(f64_col(&df, name)?);
        }
        Ok(Self {
            n: df.height(),
            cont,
            lat: f64_col(&df, "lat")?,
            lon: f64_col(&df, "lon")?,
            zoning: str_col(&df, "zoning")?,
            nbhd: str_col(&df, "neighbourhood")?,
            h3: df.column("h3_8")?.u64()?.into_no_null_iter().collect(),
            log_value: f64_col(&df, "log_value")?,
            year: df
                .column("year")?
                .cast(&DataType::Int32)?
                .i32()?
                .into_no_null_iter()
                .collect(),
            account: str_col(&df, "account")?,
            address: str_col(&df, "address")?,
        })
    }
}

/// Canonicalize an address for matching: uppercase, trim, collapse whitespace,
/// and render integral numeric tokens without a decimal (the 2024+ roll stores
/// house numbers as floats like "10825.0", older years as "10825").
pub fn normalize_address(s: &str) -> String {
    s.split_whitespace()
        .map(|tok| match tok.parse::<f64>() {
            Ok(f) if f.fract() == 0.0 && f.abs() < 1e15 => (f as i64).to_string(),
            _ => tok.to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
        .to_uppercase()
}

/// Path for ensemble member `m`: `weights.safetensors` -> `weights.{m}.safetensors`.
pub fn member_path(base: &Path, m: usize) -> PathBuf {
    let ext = base
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("safetensors");
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("weights");
    let mut p = base.to_path_buf();
    p.set_file_name(format!("{stem}.{m}.{ext}"));
    p
}

/// 90/10 train/val split keyed on a hash of the account id (so all years of a
/// property land on the same side — no leakage across the split).
pub fn account_is_val(account: &str) -> bool {
    let mut h: u64 = 1469598103934665603; // FNV-1a
    for b in account.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h % 10 == 0
}

/// Fit a [`FeatureSpec`] over the rows selected by `train_mask`.
pub fn fit_spec(raw: &RawData, train_mask: &[bool]) -> FeatureSpec {
    let mut cont_mean = Vec::with_capacity(CONT_COLS.len());
    let mut cont_std = Vec::with_capacity(CONT_COLS.len());
    for (j, (_, log1p)) in CONT_COLS.iter().enumerate() {
        let mut sum = 0.0;
        let mut cnt = 0.0;
        for i in 0..raw.n {
            if train_mask[i] {
                sum += transform_scalar(raw.cont[j][i], *log1p);
                cnt += 1.0;
            }
        }
        let mean = sum / cnt;
        let mut var = 0.0;
        for i in 0..raw.n {
            if train_mask[i] {
                let d = transform_scalar(raw.cont[j][i], *log1p) - mean;
                var += d * d;
            }
        }
        let std = (var / cnt).sqrt().max(1e-6);
        cont_mean.push(mean);
        cont_std.push(std);
    }

    let (mut lat_min, mut lat_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut lon_min, mut lon_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..raw.n {
        if train_mask[i] {
            lat_min = lat_min.min(raw.lat[i]);
            lat_max = lat_max.max(raw.lat[i]);
            lon_min = lon_min.min(raw.lon[i]);
            lon_max = lon_max.max(raw.lon[i]);
        }
    }

    let zoning_vocab = build_vocab(&raw.zoning, train_mask);
    let nbhd_vocab = build_vocab(&raw.nbhd, train_mask);
    let h3_vocab = build_vocab(&raw.h3, train_mask);

    FeatureSpec {
        cont_mean,
        cont_std,
        lat_min,
        lat_max,
        lon_min,
        lon_max,
        fourier_l: FOURIER_L,
        zoning_vocab,
        nbhd_vocab,
        h3_vocab,
    }
}

fn transform_scalar(v: f64, log1p: bool) -> f64 {
    if log1p { (v.max(0.0)).ln_1p() } else { v }
}

fn build_vocab<T: Clone + Ord>(values: &[T], train_mask: &[bool]) -> Vec<T> {
    let mut set: Vec<T> = values
        .iter()
        .zip(train_mask)
        .filter(|(_, m)| **m)
        .map(|(v, _)| v.clone())
        .collect();
    set.sort();
    set.dedup();
    set
}

fn lookup<T: Eq + std::hash::Hash>(map: &HashMap<&T, i64>, key: &T) -> i64 {
    map.get(key).copied().unwrap_or(UNK)
}

/// Model-ready tensors for every row, on `device`.
pub struct Tensors {
    pub cont: Tensor,
    pub fourier: Tensor,
    pub zoning: Tensor,
    pub nbhd: Tensor,
    pub h3: Tensor,
    pub log_value: Tensor,
}

impl Tensors {
    /// Gather the rows in `idx` into a new (smaller) `Tensors` batch.
    pub fn select(&self, idx: &Tensor) -> Tensors {
        Tensors {
            cont: self.cont.index_select(0, idx),
            fourier: self.fourier.index_select(0, idx),
            zoning: self.zoning.index_select(0, idx),
            nbhd: self.nbhd.index_select(0, idx),
            h3: self.h3.index_select(0, idx),
            log_value: self.log_value.index_select(0, idx),
        }
    }
}

/// Shared opening of every scoring subcommand: device, fitted spec (sibling
/// `.spec.json` of `weights`), raw rows from `input`, and the built tensors.
pub fn load_ctx(weights: &Path, input: &Path) -> Result<(Device, FeatureSpec, RawData, Tensors)> {
    let device = Device::cuda_if_available();
    let spec = FeatureSpec::load(&weights.with_extension("spec.json"))?;
    let raw = RawData::from_parquet(input)?;
    let t = build_tensors(&raw, &spec, device);
    Ok((device, spec, raw, t))
}

/// Apply `spec` to `raw`, producing tensors on `device`.
pub fn build_tensors(raw: &RawData, spec: &FeatureSpec, device: Device) -> Tensors {
    let n = raw.n;
    let dc = CONT_COLS.len();

    let mut cont = vec![0f32; n * dc];
    for (j, (_, log1p)) in CONT_COLS.iter().enumerate() {
        let (m, s) = (spec.cont_mean[j], spec.cont_std[j]);
        for i in 0..n {
            let v = (transform_scalar(raw.cont[j][i], *log1p) - m) / s;
            cont[i * dc + j] = v as f32;
        }
    }

    let df = spec.fourier_dim() as usize;
    let mut fourier = vec![0f32; n * df];
    let lat_span = (spec.lat_max - spec.lat_min).max(1e-9);
    let lon_span = (spec.lon_max - spec.lon_min).max(1e-9);
    for i in 0..n {
        let latn = ((raw.lat[i] - spec.lat_min) / lat_span) as f32;
        let lonn = ((raw.lon[i] - spec.lon_min) / lon_span) as f32;
        let base = i * df;
        fourier[base] = latn;
        fourier[base + 1] = lonn;
        for k in 0..spec.fourier_l {
            let f = (2f32).powi(k as i32) * std::f32::consts::PI;
            let o = base + 2 + (k as usize) * 4;
            fourier[o] = (f * latn).sin();
            fourier[o + 1] = (f * latn).cos();
            fourier[o + 2] = (f * lonn).sin();
            fourier[o + 3] = (f * lonn).cos();
        }
    }

    let zmap: HashMap<&String, i64> = spec
        .zoning_vocab
        .iter()
        .enumerate()
        .map(|(i, v)| (v, i as i64 + 1))
        .collect();
    let nmap: HashMap<&String, i64> = spec
        .nbhd_vocab
        .iter()
        .enumerate()
        .map(|(i, v)| (v, i as i64 + 1))
        .collect();
    let hmap: HashMap<&u64, i64> = spec
        .h3_vocab
        .iter()
        .enumerate()
        .map(|(i, v)| (v, i as i64 + 1))
        .collect();

    let zoning: Vec<i64> = raw.zoning.iter().map(|v| lookup(&zmap, v)).collect();
    let nbhd: Vec<i64> = raw.nbhd.iter().map(|v| lookup(&nmap, v)).collect();
    let h3: Vec<i64> = raw.h3.iter().map(|v| lookup(&hmap, v)).collect();
    let logv: Vec<f32> = raw.log_value.iter().map(|v| *v as f32).collect();

    Tensors {
        cont: Tensor::from_slice(&cont)
            .reshape([n as i64, dc as i64])
            .to_device(device),
        fourier: Tensor::from_slice(&fourier)
            .reshape([n as i64, df as i64])
            .to_device(device),
        zoning: Tensor::from_slice(&zoning).to_device(device),
        nbhd: Tensor::from_slice(&nbhd).to_device(device),
        h3: Tensor::from_slice(&h3).to_device(device),
        log_value: Tensor::from_slice(&logv)
            .to_kind(Kind::Float)
            .to_device(device),
    }
}
