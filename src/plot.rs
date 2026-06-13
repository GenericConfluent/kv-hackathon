//! Plotting stage: renders diagnostics with `plotters`.
//!
//!   * price_level.svg      — recovered per-year price index (inflation)
//!   * value_map_<y>.svg    — intrinsic log-value g across the city (one year)
//!   * residual_map_<y>.svg — log_value - g - level(t): where the model misses
//!   * phi_pca.svg          — 2-D PCA of the embedding φ, coloured by g
//!
//! Output is vector SVG (crisp text/axes); the dense scatter layers are
//! subsampled before drawing so the files stay light enough to embed.
//!
//! All scoring reuses the inference helpers so the numbers match `infer`.

use std::path::{Path, PathBuf};

use anyhow::Result;
use plotters::prelude::*;
use tch::{Device, Kind, Tensor};

use crate::features::{self, FeatureSpec, RawData};
use crate::infer;

pub struct Args {
    pub weights: PathBuf,
    pub input: PathBuf,
    pub outdir: PathBuf,
    pub year: i32,
    pub sample: usize,
}

/// Jet-ish colormap for x in [0, 1] (sequential).
fn jet(x: f64) -> RGBColor {
    let x = x.clamp(0.0, 1.0);
    let stops = [
        (0.0, (0, 0, 140)),
        (0.35, (0, 160, 220)),
        (0.6, (120, 200, 80)),
        (0.8, (240, 200, 40)),
        (1.0, (200, 30, 30)),
    ];
    for w in stops.windows(2) {
        let (a, ca) = w[0];
        let (b, cb) = w[1];
        if x <= b {
            let f = (x - a) / (b - a).max(1e-9);
            return RGBColor(
                (ca.0 as f64 + f * (cb.0 as f64 - ca.0 as f64)) as u8,
                (ca.1 as f64 + f * (cb.1 as f64 - ca.1 as f64)) as u8,
                (ca.2 as f64 + f * (cb.2 as f64 - ca.2 as f64)) as u8,
            );
        }
    }
    RGBColor(200, 30, 30)
}

/// Diverging blue-white-red colormap for x in [-1, 1] (centred at 0).
fn diverging(x: f64) -> RGBColor {
    let x = x.clamp(-1.0, 1.0);
    if x >= 0.0 {
        RGBColor(255, (255.0 * (1.0 - x)) as u8, (255.0 * (1.0 - x)) as u8)
    } else {
        RGBColor((255.0 * (1.0 + x)) as u8, (255.0 * (1.0 + x)) as u8, 255)
    }
}

/// `[lo, hi]` percentile bounds of a slice (p in 0..1).
fn percentiles(v: &[f64], lo: f64, hi: f64) -> (f64, f64) {
    let mut s: Vec<f64> = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let at = |p: f64| s[((p * (s.len() - 1) as f64).round() as usize).min(s.len() - 1)];
    (at(lo), at(hi))
}

const BG: RGBColor = RGBColor(18, 20, 28);
const FG: RGBColor = RGBColor(210, 212, 222);
const GRID: RGBColor = RGBColor(44, 46, 58);

/// Cap on points drawn into a scatter SVG (maps + φ PCA), so the vector files
/// stay small enough to embed. Subsampled with a uniform step.
const MAP_MAX_POINTS: usize = 35_000;

/// Draw a vertical colourbar (with min/mid/max labels) into its own area.
fn draw_colorbar(
    area: &DrawingArea<SVGBackend<'_>, plotters::coord::Shift>,
    vlo: f64,
    vhi: f64,
    cmap: &impl Fn(f64) -> RGBColor,
    diverging: bool,
) -> Result<()> {
    let (_w, h) = area.dim_in_pixel();
    let (x0, x1) = (14i32, 40i32);
    let (top, bot) = (40i32, h as i32 - 40);
    for py in top..bot {
        let frac = 1.0 - (py - top) as f64 / (bot - top) as f64; // 1 at top
        let v = vlo + frac * (vhi - vlo);
        let c = if diverging {
            cmap(v / vhi.max(1e-9))
        } else {
            cmap(frac)
        };
        area.draw(&Rectangle::new([(x0, py), (x1, py + 1)], c.filled()))?;
    }
    area.draw(&Rectangle::new([(x0, top), (x1, bot)], FG.stroke_width(1)))?;
    let style = ("sans-serif", 24).into_font().color(&FG);
    for (frac, py) in [(1.0, top), (0.5, (top + bot) / 2), (0.0, bot - 1)] {
        let v = vlo + frac * (vhi - vlo);
        area.draw_text(&format!("{v:+.2}"), &style, (x1 + 8, py - 14))?;
    }
    Ok(())
}

pub fn run(args: &Args) -> Result<()> {
    std::fs::create_dir_all(&args.outdir)?;
    let (device, spec, raw, t) = features::load_ctx(&args.weights, &args.input)?;
    let ens = infer::load_ensemble(&args.weights, &spec, device)?;
    println!("loaded {} ensemble member(s); scoring...", ens.models.len());
    let g = infer::ensemble_g(&ens, &t, raw.n, device);
    let level = infer::price_level(&raw.year, &raw.log_value, &g);

    plot_price_level(&level, &args.outdir.join("price_level.svg"))?;

    // Spatial maps for the chosen year.
    let rows: Vec<usize> = (0..raw.n).filter(|&i| raw.year[i] == args.year).collect();
    if rows.is_empty() {
        anyhow::bail!("no rows for year {}", args.year);
    }
    let gv: Vec<f64> = rows.iter().map(|&i| g[i]).collect();
    // Residual = (log_value - g) minus this year's own mean of (log_value - g),
    // i.e. the part of value not explained by g or the year's price level. This
    // centres on 0 and absorbs g's arbitrary global additive constant.
    let year_mean: f64 =
        rows.iter().map(|&i| raw.log_value[i] - g[i]).sum::<f64>() / rows.len() as f64;
    let resv: Vec<f64> = rows
        .iter()
        .map(|&i| raw.log_value[i] - g[i] - year_mean)
        .collect();
    plot_spatial(
        &raw,
        &spec,
        &rows,
        &gv,
        jet,
        false,
        &format!("Intrinsic value  g  ({})", args.year),
        &args.outdir.join(format!("value_map_{}.svg", args.year)),
    )?;
    plot_spatial(
        &raw,
        &spec,
        &rows,
        &resv,
        diverging,
        true,
        &format!("Residual  log(value) - g - level  ({})", args.year),
        &args.outdir.join(format!("residual_map_{}.svg", args.year)),
    )?;

    plot_phi_pca(&raw, &spec, &ens, &t, &g, args, device)?;

    println!("wrote plots to {}", args.outdir.display());
    Ok(())
}

fn plot_price_level(level: &std::collections::HashMap<i32, f64>, path: &Path) -> Result<()> {
    let mut years: Vec<i32> = level.keys().copied().collect();
    years.sort();
    let pts: Vec<(i32, f64)> = years.iter().map(|&y| (y, level[&y].exp())).collect();
    let ymax = pts.iter().map(|p| p.1).fold(1.0, f64::max) * 1.03;
    let accent = RGBColor(255, 99, 71);

    let root = SVGBackend::new(path, (960, 600)).into_drawing_area();
    root.fill(&BG)?;
    let (header, body) = root.split_vertically(78);
    header.draw_text(
        "Recovered price level (relative to first year)",
        &("sans-serif", 36).into_font().color(&FG),
        (18, 8),
    )?;
    if years.contains(&2024) {
        header.draw_text(
            "(vertical line: 2024 zoning/cohort break)",
            &("sans-serif", 22).into_font().color(&FG.mix(0.7)),
            (20, 50),
        )?;
    }
    let mut chart = ChartBuilder::on(&body)
        .margin(15)
        .x_label_area_size(62)
        .y_label_area_size(92)
        .build_cartesian_2d(years[0]..*years.last().unwrap(), 0.95..ymax)?;
    chart
        .configure_mesh()
        .light_line_style(GRID)
        .bold_line_style(GRID.mix(0.0))
        .axis_style(GRID)
        .x_labels(8)
        .label_style(("sans-serif", 26).into_font().color(&FG))
        .axis_desc_style(("sans-serif", 30).into_font().color(&FG))
        .x_desc("assessment year")
        .y_desc("level (x)")
        .draw()?;
    // Filled area under the line.
    chart.draw_series(AreaSeries::new(
        pts.iter().map(|&(x, y)| (x, y)),
        0.95,
        accent.mix(0.15),
    ))?;
    chart.draw_series(LineSeries::new(pts.clone(), accent.stroke_width(3)))?;
    chart.draw_series(
        pts.iter()
            .map(|&(x, y)| Circle::new((x, y), 4, accent.filled())),
    )?;
    // Flag the 2024 cohort-composition break with a vertical marker line.
    if years.contains(&2024) {
        chart.draw_series(std::iter::once(PathElement::new(
            vec![(2024, 0.95), (2024, ymax)],
            FG.mix(0.45).stroke_width(1),
        )))?;
    }
    root.present()?;
    Ok(())
}

/// Scatter properties (projected to metres for correct aspect), coloured by
/// `vals`. `diverging` symmetrises the colour scale about 0; otherwise it uses
/// 2–98 percentile bounds. Dark theme + colourbar.
fn plot_spatial(
    raw: &RawData,
    spec: &FeatureSpec,
    rows: &[usize],
    vals: &[f64],
    cmap: impl Fn(f64) -> RGBColor,
    diverging: bool,
    title: &str,
    path: &Path,
) -> Result<()> {
    // Local equirectangular projection -> metres, so the city isn't squished.
    let lat0 = (spec.lat_min + spec.lat_max) / 2.0;
    let mut pts: Vec<(f64, f64, f64)> = rows
        .iter()
        .zip(vals)
        .map(|(&i, &v)| {
            let [x, y] = crate::util::project(raw.lat[i], raw.lon[i], lat0, spec.lon_min);
            (x, y, v)
        })
        .collect();
    // Subsample for the vector backend: one year is ~150k points, which makes a
    // multi-MB SVG. A uniform step keeps the spatial pattern while staying light.
    if pts.len() > MAP_MAX_POINTS {
        let step = pts.len().div_ceil(MAP_MAX_POINTS);
        pts = pts.into_iter().step_by(step).collect();
    }

    let (xlo, xhi) = percentiles(&pts.iter().map(|p| p.0).collect::<Vec<_>>(), 0.001, 0.999);
    let (ylo, yhi) = percentiles(&pts.iter().map(|p| p.1).collect::<Vec<_>>(), 0.001, 0.999);
    let (vlo, vhi) = if diverging {
        let m = percentiles(vals, 0.02, 0.98);
        let a = m.0.abs().max(m.1.abs());
        (-a, a)
    } else {
        percentiles(vals, 0.02, 0.98)
    };
    let norm = |v: f64| {
        if diverging {
            v.clamp(vlo, vhi) / vhi.max(1e-9)
        } else {
            ((v - vlo) / (vhi - vlo).max(1e-9)).clamp(0.0, 1.0)
        }
    };

    // Size the canvas to the data aspect ratio (equal metres per pixel).
    let map_h = 1000u32;
    let map_w = ((xhi - xlo) / (yhi - ylo) * map_h as f64)
        .round()
        .clamp(360.0, 1500.0) as u32;
    let (cbar_w, header_h) = (210u32, 84i32);
    let root =
        SVGBackend::new(path, (map_w + cbar_w, map_h + header_h as u32)).into_drawing_area();
    root.fill(&BG)?;
    let (header, body) = root.split_vertically(header_h);
    header.draw_text(title, &("sans-serif", 52).into_font().color(&FG), (18, 16))?;
    let (map_area, cbar_area) = body.split_horizontally(map_w);

    let mut chart = ChartBuilder::on(&map_area)
        .margin(10)
        .x_label_area_size(66)
        .y_label_area_size(128)
        .build_cartesian_2d(xlo..xhi, ylo..yhi)?;
    chart
        .configure_mesh()
        .light_line_style(GRID)
        .bold_line_style(GRID.mix(0.0))
        .axis_style(GRID)
        .x_labels(6)
        .y_labels(6)
        .label_style(("sans-serif", 28).into_font().color(&FG))
        .axis_desc_style(("sans-serif", 32).into_font().color(&FG))
        .x_desc("easting (m)")
        .y_desc("northing (m)")
        .draw()?;
    chart.draw_series(
        pts.iter()
            .map(|&(x, y, v)| Circle::new((x, y), 1, cmap(norm(v)).filled())),
    )?;
    draw_colorbar(&cbar_area, vlo, vhi, &cmap, diverging)?;
    root.present()?;
    Ok(())
}

pub struct SpectrumArgs {
    pub weights: PathBuf,
    pub input: PathBuf,
    pub sample: usize,
}

/// Singular-value spectrum + effective-rank metrics of the member-0 embedding φ
/// over a sample of rows — a quick check of how high-dimensional the learned
/// representation actually is (vs. having collapsed toward the value axis).
pub fn spectrum(args: &SpectrumArgs) -> Result<()> {
    let (device, spec, raw, t) = features::load_ctx(&args.weights, &args.input)?;
    let ens = infer::load_ensemble(&args.weights, &spec, device)?;

    let step = (raw.n / args.sample.max(1)).max(1);
    let idx: Vec<i64> = (0..raw.n).step_by(step).map(|i| i as i64).collect();
    let (phi, dim) = infer::embed(&ens.models[0], &t, &idx, device);
    let m = idx.len();
    println!("φ sample: {m} rows × {dim} dims (member 0)");

    let x = Tensor::from_slice(&phi)
        .reshape([m as i64, dim as i64])
        .to_kind(Kind::Float);
    let xc = &x - x.mean_dim(0, true, Kind::Float);
    let (_u, s, _v) = xc.svd(false, true); // singular values only, descending
    let s: Vec<f64> = Vec::<f32>::try_from(s.to_device(Device::Cpu))
        .unwrap()
        .into_iter()
        .map(|v| v as f64)
        .collect();

    // Variance carried by PC i is proportional to σ_i². Report ratios + cumulative.
    let var: Vec<f64> = s.iter().map(|v| v * v).collect();
    let total: f64 = var.iter().sum();
    let sum_sq: f64 = var.iter().map(|v| v * v).sum();
    let participation = total * total / sum_sq;
    let entropy: f64 = var
        .iter()
        .map(|v| v / total)
        .filter(|&p| p > 0.0)
        .map(|p| -p * p.ln())
        .sum();
    let erank = entropy.exp();
    let stable_rank = total / var[0];

    println!("\n  PC   singular     var%    cum%");
    let mut cum = 0.0;
    for (i, (&sv, &v)) in s.iter().zip(&var).enumerate() {
        cum += v / total;
        if i < 24 {
            println!(
                "  {:>3}  {:>9.4}  {:>6.2}  {:>6.2}",
                i + 1,
                sv,
                100.0 * v / total,
                100.0 * cum
            );
        }
    }
    let n90 = (0..dim)
        .scan(0.0, |c, i| {
            *c += var[i] / total;
            Some(*c)
        })
        .position(|c| c >= 0.90)
        .map(|p| p + 1)
        .unwrap_or(dim);
    let n99 = (0..dim)
        .scan(0.0, |c, i| {
            *c += var[i] / total;
            Some(*c)
        })
        .position(|c| c >= 0.99)
        .map(|p| p + 1)
        .unwrap_or(dim);

    // RMS per-dimension std (sets the scale for a VICReg variance floor γ):
    // Σσ² = ‖Xc‖_F² = m · Σ_dim var_dim, so mean per-dim var = Σσ²/(m·dim).
    let rms_std = (total / (m as f64 * dim as f64)).sqrt();
    println!("\n  RMS per-dim std (γ scale): {rms_std:.3}");
    println!("\n  effective rank (of {dim}):");
    println!("    participation ratio (Σσ²)²/Σσ⁴ : {participation:.2}");
    println!("    entropy effective rank exp(H)  : {erank:.2}");
    println!("    stable rank  Σσ²/σ_max²        : {stable_rank:.2}");
    println!("    PCs for 90% / 99% variance     : {n90} / {n99}");
    Ok(())
}

fn plot_phi_pca(
    raw: &RawData,
    _spec: &FeatureSpec,
    ens: &infer::Ensemble,
    t: &crate::features::Tensors,
    g: &[f64],
    args: &Args,
    device: Device,
) -> Result<()> {
    // Sample rows evenly and embed with member 0 (φ spaces aren't aligned
    // across members, so we project a single member's geometry).
    let step = (raw.n / args.sample.max(1)).max(1);
    let idx: Vec<i64> = (0..raw.n).step_by(step).map(|i| i as i64).collect();
    let (phi, dim) = infer::embed(&ens.models[0], t, &idx, device);

    let m = idx.len();
    let x = Tensor::from_slice(&phi)
        .reshape([m as i64, dim as i64])
        .to_kind(Kind::Float);
    let xc = &x - x.mean_dim(0, true, Kind::Float);
    // Driver-free SVD (CPU); `svd` returns V directly (columns = components).
    let (_u, _s, v) = xc.svd(true, true);
    let comps = v.narrow(1, 0, 2); // [dim, 2]
    let scores = xc.matmul(&comps); // [m, 2]
    let scores: Vec<f32> = Vec::try_from(scores.reshape([-1]).to_device(Device::Cpu)).unwrap();

    let gv: Vec<f64> = idx.iter().map(|&i| g[i as usize]).collect();
    let (glo, ghi) = percentiles(&gv, 0.02, 0.98);
    let xs: Vec<f64> = (0..m).map(|i| scores[i * 2] as f64).collect();
    let ys: Vec<f64> = (0..m).map(|i| scores[i * 2 + 1] as f64).collect();
    let (xlo, xhi) = percentiles(&xs, 0.005, 0.995);
    let (ylo, yhi) = percentiles(&ys, 0.005, 0.995);

    let path = args.outdir.join("phi_pca.svg");
    let (map_w, map_h, cbar_w, header_h) = (1000u32, 900u32, 210u32, 84i32);
    let root =
        SVGBackend::new(&path, (map_w + cbar_w, map_h + header_h as u32)).into_drawing_area();
    root.fill(&BG)?;
    let (header, body) = root.split_vertically(header_h);
    header.draw_text(
        "Embedding φ (PCA), coloured by intrinsic value g",
        &("sans-serif", 52).into_font().color(&FG),
        (18, 16),
    )?;
    let (map_area, cbar_area) = body.split_horizontally(map_w);
    let mut chart = ChartBuilder::on(&map_area)
        .margin(10)
        .x_label_area_size(66)
        .y_label_area_size(92)
        .build_cartesian_2d(xlo..xhi, ylo..yhi)?;
    chart
        .configure_mesh()
        .light_line_style(GRID)
        .bold_line_style(GRID.mix(0.0))
        .axis_style(GRID)
        .x_labels(6)
        .y_labels(6)
        .label_style(("sans-serif", 28).into_font().color(&FG))
        .axis_desc_style(("sans-serif", 32).into_font().color(&FG))
        .x_desc("PC1")
        .y_desc("PC2")
        .draw()?;
    // Subsample for the vector backend (one circle per point in the SVG).
    let step = (m / MAP_MAX_POINTS).max(1);
    chart.draw_series((0..m).step_by(step).map(|i| {
        let c = jet(((gv[i] - glo) / (ghi - glo).max(1e-9)).clamp(0.0, 1.0));
        Circle::new((xs[i], ys[i]), 1, c.filled())
    }))?;
    draw_colorbar(&cbar_area, glo, ghi, &jet, false)?;
    root.present()?;
    Ok(())
}
