use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

mod eval;
mod export;
mod features;
mod infer;
mod model;
mod plot;
mod preprocess;
mod train;

/// Edmonton residential value / comparables pipeline.
///
/// Each major ML stage is a subcommand so the workflow can be re-run piecewise,
/// notebook style.
#[derive(Parser)]
#[command(about, version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Build the cached feature table (parquet) from the raw city datasets.
    Preprocess {
        /// Directory holding the raw city CSVs.
        #[arg(short, long, default_value = "data")]
        data_dir: PathBuf,
        /// Output parquet path.
        #[arg(short, long, default_value = "data/processed.parquet")]
        output: PathBuf,
    },
    /// Print a summary of a processed parquet (schema, ranges, nulls).
    Stats {
        #[arg(short, long, default_value = "data/processed.parquet")]
        input: PathBuf,
    },
    /// Train the Siamese value/embedding tower (within-year pairwise log-ratio).
    Train {
        #[arg(short, long, default_value = "data/processed.parquet")]
        input: PathBuf,
        #[arg(short, long, default_value = "weights.safetensors")]
        output: PathBuf,
        #[arg(short, long, default_value_t = 20)]
        epochs: usize,
        #[arg(short, long, default_value_t = 4096)]
        batch_size: usize,
        #[arg(short, long, default_value_t = 1e-3)]
        lr: f64,
        /// Number of ensemble members (each seeded + bagged differently).
        #[arg(short, long, default_value_t = 1)]
        members: usize,
        /// Weight on the temporal-consistency term (same property across years
        /// maps to the same φ). 0 disables it; keep modest to avoid collapse.
        #[arg(long, default_value_t = 0.1)]
        tc_weight: f64,
        /// Weight on the trend heads (predict per-property appreciation +
        /// volatility from φ to enrich its off-value directions). 0 disables.
        /// Higher = more off-value richness but a small value-comp-quality cost.
        #[arg(long, default_value_t = 0.05)]
        trend_weight: f64,
    },
    /// Value a property from comparables, ranked in the learned embedding space.
    Infer {
        /// Account number to value (or use --address).
        account: Option<String>,
        /// Street address to value, e.g. "10821 150 STREET NW".
        #[arg(short = 'A', long)]
        address: Option<String>,
        #[arg(short, long, default_value = "weights.safetensors")]
        weights: PathBuf,
        #[arg(short, long, default_value = "data/processed.parquet")]
        input: PathBuf,
        /// Target assessment year (default: the latest year for the account).
        #[arg(short, long)]
        year: Option<i32>,
        /// Number of comparables to aggregate.
        #[arg(short, long, default_value_t = 10)]
        k: usize,
        /// Spatial prefilter radius in km.
        #[arg(short, long, default_value_t = 2.0)]
        radius_km: f64,
        /// Dump query + comparables as GeoJSON (for the Mapbox overlay).
        #[arg(short, long)]
        geojson: Option<PathBuf>,
        /// Output format: plaintext (human) or json (machine-readable).
        #[arg(long, value_enum, default_value_t = infer::OutputFormat::Plaintext)]
        format: infer::OutputFormat,
    },
    /// Export a city-wide point CSV (lon,lat,g,gc,value) for the Blender scene.
    Export {
        #[arg(short, long, default_value = "weights.safetensors")]
        weights: PathBuf,
        #[arg(short, long, default_value = "data/processed.parquet")]
        input: PathBuf,
        #[arg(short, long, default_value = "demo/city.csv")]
        output: PathBuf,
        #[arg(short, long, default_value_t = 2025)]
        year: i32,
    },
    /// Evaluate the embedding space for comparison (kNN value MAE vs baselines).
    Eval {
        #[arg(short, long, default_value = "weights.safetensors")]
        weights: PathBuf,
        #[arg(short, long, default_value = "data/processed.parquet")]
        input: PathBuf,
        /// Number of comparables retrieved per query.
        #[arg(short, long, default_value_t = 10)]
        k: usize,
        /// Spatial prefilter radius in km.
        #[arg(short, long, default_value_t = 2.0)]
        radius_km: f64,
        /// Number of held-out query properties to evaluate.
        #[arg(short, long, default_value_t = 1500)]
        queries: usize,
        #[arg(short, long, default_value_t = 1)]
        seed: u64,
    },
    /// Print the φ singular-value spectrum + effective-rank metrics.
    Spectrum {
        #[arg(short, long, default_value = "weights.safetensors")]
        weights: PathBuf,
        #[arg(short, long, default_value = "data/processed.parquet")]
        input: PathBuf,
        /// Approximate number of rows to sample.
        #[arg(short, long, default_value_t = 20000)]
        sample: usize,
    },
    /// Render diagnostic plots (price level, value/residual maps, φ PCA).
    Plot {
        #[arg(short, long, default_value = "weights.safetensors")]
        weights: PathBuf,
        #[arg(short, long, default_value = "data/processed.parquet")]
        input: PathBuf,
        #[arg(short, long, default_value = "plots")]
        outdir: PathBuf,
        /// Year for the spatial maps.
        #[arg(short, long, default_value_t = 2023)]
        year: i32,
        /// Approximate number of points to sample for the φ PCA plot.
        #[arg(short, long, default_value_t = 60000)]
        sample: usize,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Preprocess { data_dir, output } => preprocess::run(&data_dir, &output)?,
        Command::Stats { input } => preprocess::stats(&input)?,
        Command::Train {
            input,
            output,
            epochs,
            batch_size,
            lr,
            members,
            tc_weight,
            trend_weight,
        } => train::run(
            &input,
            &output,
            epochs,
            batch_size,
            lr,
            members,
            train::RegCfg {
                tc_weight,
                trend_weight,
            },
        )?,
        Command::Infer {
            account,
            address,
            weights,
            input,
            year,
            k,
            radius_km,
            geojson,
            format,
        } => infer::run(&infer::Args {
            weights,
            input,
            account,
            address,
            year,
            k,
            radius_km,
            geojson,
            format,
        })?,
        Command::Export {
            weights,
            input,
            output,
            year,
        } => export::run(&export::Args {
            weights,
            input,
            output,
            year,
        })?,
        Command::Eval {
            weights,
            input,
            k,
            radius_km,
            queries,
            seed,
        } => eval::run(&eval::Args {
            weights,
            input,
            k,
            radius_km,
            queries,
            seed,
        })?,
        Command::Spectrum {
            weights,
            input,
            sample,
        } => plot::spectrum(&plot::SpectrumArgs {
            weights,
            input,
            sample,
        })?,
        Command::Plot {
            weights,
            input,
            outdir,
            year,
            sample,
        } => plot::run(&plot::Args {
            weights,
            input,
            outdir,
            year,
            sample,
        })?,
    }
    Ok(())
}
