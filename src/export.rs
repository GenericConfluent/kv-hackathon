//! Export stage: dump a city-wide point table (lon, lat, intrinsic value g,
//! year-centred g, assessed value) for one assessment year, as CSV. Feeds the
//! Blender data-driven city scene (see demo/city_blender.py). Scoring reuses the
//! inference helpers so the numbers match `infer`/`plot`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use tch::Device;

use crate::features::{self, FeatureSpec, RawData};
use crate::infer;

pub struct Args {
    pub weights: PathBuf,
    pub input: PathBuf,
    pub output: PathBuf,
    pub year: i32,
}

pub fn run(args: &Args) -> Result<()> {
    let device = Device::cuda_if_available();
    let spec = FeatureSpec::load(&args.weights.with_extension("spec.json"))?;
    let raw = RawData::from_parquet(&args.input)?;
    let t = features::build_tensors(&raw, &spec, device);

    let ens = infer::load_ensemble(&args.weights, &spec, device)?;
    println!("loaded {} ensemble member(s); scoring...", ens.models.len());
    let g = infer::ensemble_g(&ens, &t, raw.n, device);

    let rows: Vec<usize> = (0..raw.n).filter(|&i| raw.year[i] == args.year).collect();
    if rows.is_empty() {
        bail!("no rows for year {}", args.year);
    }
    let mean_g = rows.iter().map(|&i| g[i]).sum::<f64>() / rows.len() as f64;

    let mut s = String::from("lon,lat,g,gc,value\n");
    for &i in &rows {
        let _ = writeln!(
            s,
            "{:.6},{:.6},{:.5},{:.5},{:.0}",
            raw.lon[i],
            raw.lat[i],
            g[i],
            g[i] - mean_g, // year-centred -> nice diverging colour scale
            raw.log_value[i].exp(),
        );
    }
    if let Some(parent) = Path::new(&args.output).parent() {
        std::fs::create_dir_all(parent).ok();
    }
    std::fs::write(&args.output, s)
        .with_context(|| format!("writing {}", args.output.display()))?;
    println!(
        "wrote {} city points ({}) -> {}",
        rows.len(),
        args.year,
        args.output.display()
    );
    Ok(())
}
