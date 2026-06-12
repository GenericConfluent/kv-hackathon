//! Preprocessing stage.
//!
//! Reads the City of Edmonton historical assessment roll plus the environmental
//! datasets (parks, crime, bylaw complaints, building permits) and emits a single
//! cached parquet keyed on (account, year). Each row carries:
//!
//!   * structural features  — age, lot size, garage
//!   * categorical features — zoning, neighbourhood, H3 cell
//!   * coordinates          — lat/lon (for Fourier features + comp radius queries)
//!   * the target           — assessed value (and its log)
//!   * engineered context   — the "novel positional" features: proximity / density
//!                            of parks, crime, bylaw complaints, and recent permits
//!
//! Scope decisions (see project discussion):
//!   * detached / low-density residential only (RF1-type zoning, lot size > 0)
//!   * assessment years 2012..=2025 (latest in this dump; spans the 2024 zoning
//!     bylaw overhaul — see LOW_DENSITY_ZONES)
//!   * context features are spatial densities within a fixed radius; parks/crime/
//!     bylaw are treated as a static snapshot, permits use a trailing year window
//!     (the development / gentrification signal) since their dates are clean.

use std::path::Path;

use anyhow::{Context, Result, bail};
use h3o::{LatLng, Resolution};
use kiddo::{KdTree, SquaredEuclidean};
use polars::prelude::*;
use rayon::prelude::*;

/// Low-density / small-scale residential zoning codes we keep. Spans Edmonton's
/// 2024 zoning-bylaw overhaul: pre-2024 codes (RF1 = single detached, RSL =
/// residential small lot, RPL = planned lot) and the post-2024 successors
/// (RS = small scale residential, the direct RF1 analog; RSF, RSM = smaller-lot
/// small-scale categories). Note the cohort widens slightly at 2024.
const LOW_DENSITY_ZONES: &[&str] = &["RF1", "RSL", "RPL", "RS", "RSF", "RSM"];

/// Radius (metres) for the density-style context features.
const CONTEXT_RADIUS_M: f64 = 1000.0;
/// Trailing window (years, inclusive) for the permit development signal:
/// permits with YEAR in [assessment_year - WINDOW + 1, assessment_year].
const PERMIT_WINDOW_YEARS: i32 = 3;
/// H3 resolution for the region embedding cell (~0.46 km avg edge at res 8).
const H3_RES: Resolution = Resolution::Eight;

// Local equirectangular projection centred on Edmonton. At city scale this is
// accurate to well under a metre and lets us use a plain Euclidean KD-tree.
const LAT0: f64 = 53.54;
const LON0: f64 = -113.49;
const EARTH_R_M: f64 = 6_371_000.0;
const MERC_ORIGIN: f64 = 20_037_508.342_789_244;

fn project(lat: f64, lon: f64) -> [f64; 2] {
    let x = EARTH_R_M * LAT0.to_radians().cos() * (lon - LON0).to_radians();
    let y = EARTH_R_M * (lat - LAT0).to_radians();
    [x, y]
}

/// Inverse Web Mercator (EPSG:3857) -> WGS84 lat/lon, for the crime dataset.
fn mercator_to_latlon(x: f64, y: f64) -> (f64, f64) {
    let lon = x / MERC_ORIGIN * 180.0;
    let lat = (2.0 * (y / MERC_ORIGIN * std::f64::consts::PI).exp().atan()
        - std::f64::consts::FRAC_PI_2)
        .to_degrees();
    (lat, lon)
}

/// Parse a currency / number string like "$269,500.00" or "3,200" into f64.
fn parse_num(s: &str) -> Option<f64> {
    let cleaned: String = s
        .chars()
        .filter(|c| !matches!(c, '$' | ',' | ' '))
        .collect();
    if cleaned.is_empty() {
        return None;
    }
    cleaned.parse().ok()
}

/// A KD-tree of event points (projected metres) plus a parallel payload vector.
struct PointIndex<P> {
    tree: KdTree<f64, 2>,
    payload: Vec<P>,
}

/// Deterministic sub-metre jitter (splitmix64). Many city events are geocoded
/// to a shared point (intersections, neighbourhood centroids); without this the
/// KD-tree's tie bucket overflows, and exact co-location is meaningless for the
/// 1 km density features anyway.
fn jitter(seed: u64) -> [f64; 2] {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let a = (z & 0xFFFF_FFFF) as f64 / u32::MAX as f64 - 0.5;
    let b = ((z >> 32) & 0xFFFF_FFFF) as f64 / u32::MAX as f64 - 0.5;
    [a, b]
}

impl<P: Sync> PointIndex<P> {
    fn build(points: Vec<([f64; 2], P)>) -> Self {
        let mut tree = KdTree::<f64, 2>::new();
        let mut payload = Vec::with_capacity(points.len());
        for (i, (mut xy, p)) in points.into_iter().enumerate() {
            let j = jitter(i as u64);
            xy[0] += j[0];
            xy[1] += j[1];
            tree.add(&xy, i as u64);
            payload.push(p);
        }
        Self { tree, payload }
    }

    /// Payloads of all points within `radius_m` of `xy`.
    fn within(&self, xy: &[f64; 2], radius_m: f64) -> impl Iterator<Item = &P> {
        let r2 = radius_m * radius_m;
        self.tree
            .within_unsorted::<SquaredEuclidean>(xy, r2)
            .into_iter()
            .map(move |nn| &self.payload[nn.item as usize])
    }

    /// Distance (metres) to the nearest point, or None if the index is empty.
    fn nearest_dist(&self, xy: &[f64; 2]) -> Option<f64> {
        if self.payload.is_empty() {
            return None;
        }
        Some(
            self.tree
                .nearest_one::<SquaredEuclidean>(xy)
                .distance
                .sqrt(),
        )
    }
}

/// Eagerly read a CSV with every column typed as String (we parse in Rust).
fn read_csv_all_str(path: &Path) -> Result<DataFrame> {
    CsvReadOptions::default()
        .with_has_header(true)
        .with_infer_schema_length(Some(0))
        .try_into_reader_with_file_path(Some(path.to_path_buf()))
        .with_context(|| format!("opening {}", path.display()))?
        .finish()
        .with_context(|| format!("reading {}", path.display()))
}

fn col_str<'a>(df: &'a DataFrame, name: &str) -> Result<&'a StringChunked> {
    Ok(df.column(name)?.str()?)
}

// ----- environmental indices -------------------------------------------------

fn load_parks(path: &Path) -> Result<PointIndex<f64>> {
    let df = read_csv_all_str(path)?;
    let lon = col_str(&df, "Longitude")?;
    let lat = col_str(&df, "Latitude")?;
    // "Area (m²)" has a unicode superscript in the header; grab it positionally.
    let area = df
        .select_at_idx(7)
        .context("parks missing area column")?
        .str()?;
    let mut points = Vec::new();
    for i in 0..df.height() {
        if let (Some(lo), Some(la)) = (
            lon.get(i).and_then(parse_num),
            lat.get(i).and_then(parse_num),
        ) {
            let a = area.get(i).and_then(parse_num).unwrap_or(0.0);
            points.push((project(la, lo), a));
        }
    }
    Ok(PointIndex::build(points))
}

fn load_crime(path: &Path) -> Result<PointIndex<bool>> {
    let df = read_csv_all_str(path)?;
    // First column (Occurrence_Category) carries a BOM in the header -> positional.
    let category = df
        .select_at_idx(0)
        .context("crime missing category column")?
        .str()?;
    let xs = col_str(&df, "x")?;
    let ys = col_str(&df, "y")?;
    let mut points = Vec::new();
    for i in 0..df.height() {
        if let (Some(x), Some(y)) = (xs.get(i).and_then(parse_num), ys.get(i).and_then(parse_num)) {
            let (lat, lon) = mercator_to_latlon(x, y);
            let violent = category
                .get(i)
                .map(|c| c.eq_ignore_ascii_case("Violent"))
                .unwrap_or(false);
            points.push((project(lat, lon), violent));
        }
    }
    Ok(PointIndex::build(points))
}

fn load_bylaw(path: &Path) -> Result<PointIndex<()>> {
    let df = read_csv_all_str(path)?;
    let lat = col_str(&df, "Latitude")?;
    let lon = col_str(&df, "Longitude")?;
    let mut points = Vec::new();
    for i in 0..df.height() {
        if let (Some(la), Some(lo)) = (
            lat.get(i).and_then(parse_num),
            lon.get(i).and_then(parse_num),
        ) {
            points.push((project(la, lo), ()));
        }
    }
    Ok(PointIndex::build(points))
}

/// Permit payload: (year, construction value).
fn load_permits(path: &Path) -> Result<PointIndex<(i32, f64)>> {
    let df = read_csv_all_str(path)?;
    let lat = col_str(&df, "LATITUDE")?;
    let lon = col_str(&df, "LONGITUDE")?;
    let year = col_str(&df, "YEAR")?;
    let value = col_str(&df, "CONSTRUCTION_VALUE")?;
    let mut points = Vec::new();
    for i in 0..df.height() {
        if let (Some(la), Some(lo)) = (
            lat.get(i).and_then(parse_num),
            lon.get(i).and_then(parse_num),
        ) {
            let y = year
                .get(i)
                .and_then(|s| s.trim().parse::<i32>().ok())
                .unwrap_or(0);
            let v = value.get(i).and_then(parse_num).unwrap_or(0.0);
            points.push((project(la, lo), (y, v)));
        }
    }
    Ok(PointIndex::build(points))
}

// ----- main entry point ------------------------------------------------------

/// A fully parsed property-year record before context features are attached.
struct Property {
    account: String,
    address: String,
    year: i32,
    lat: f64,
    lon: f64,
    xy: [f64; 2],
    assessed_value: f64,
    age: i32,
    lot_size: f64,
    garage: bool,
    zoning: String,
    neighbourhood: String,
    h3: u64,
}

pub fn run(data_dir: &Path, output: &Path) -> Result<()> {
    let prop_path = data_dir.join("Property_Assessment_Data_(Historical)_20260609.csv");
    if !prop_path.exists() {
        bail!("assessment roll not found at {}", prop_path.display());
    }

    println!("scanning assessment roll (filtering to low-density residential)...");
    let properties = load_properties(&prop_path)?;
    println!("  kept {} property-year records", properties.len());

    println!("building environmental indices...");
    let parks = load_parks(&data_dir.join("Parks_20260609.csv"))?;
    let crime = load_crime(&data_dir.join("Crime.csv"))?;
    let bylaw = load_bylaw(&data_dir.join("Bylaw_Complaint_Details_20260609.csv"))?;
    let permits = load_permits(&data_dir.join("General_Building_Permits_20260609.csv"))?;

    println!("computing context features...");
    let features: Vec<ContextFeatures> = properties
        .par_iter()
        .map(|p| compute_context(p, &parks, &crime, &bylaw, &permits))
        .collect();

    println!("writing {}", output.display());
    write_parquet(&properties, &features, output)?;
    println!("done.");
    Ok(())
}

/// Load a processed parquet and print schema, describe(), and null counts.
pub fn stats(input: &Path) -> Result<()> {
    let df = LazyFrame::scan_parquet(
        PlRefPath::new(input.to_str().context("non-utf8 path")?),
        Default::default(),
    )?
    .collect()?;
    println!("shape: {:?}", df.shape());
    println!("\nschema:\n{:?}", df.schema());

    // min / mean / max for the numeric feature columns.
    let numeric = [
        "assessed_value",
        "log_value",
        "age",
        "lot_size",
        "park_dist_m",
        "park_count_1km",
        "park_area_1km",
        "crime_count_1km",
        "crime_violent_1km",
        "bylaw_count_1km",
        "permit_count_3yr_1km",
        "permit_value_3yr_1km",
    ];
    let mut aggs = Vec::new();
    for c in numeric {
        aggs.push(col(c).min().alias(format!("{c}__min")));
        aggs.push(col(c).mean().alias(format!("{c}__mean")));
        aggs.push(col(c).max().alias(format!("{c}__max")));
    }
    let summary = df.clone().lazy().select(aggs).collect()?;
    println!("\nnumeric summary (min / mean / max):");
    for c in numeric {
        let g = |suffix: &str| -> String {
            summary
                .column(&format!("{c}__{suffix}"))
                .ok()
                .and_then(|s| s.get(0).ok().map(|v| format!("{v}")))
                .unwrap_or_default()
        };
        println!(
            "  {:<22} {:>16} {:>16} {:>16}",
            c,
            g("min"),
            g("mean"),
            g("max")
        );
    }

    let n = df.height();
    println!("null counts (non-zero only):");
    for col in df.columns() {
        let nulls = col.null_count();
        if nulls > 0 {
            println!("  {:<22} {nulls} / {n}", col.name().as_str());
        }
    }

    // A couple of project-specific sanity peeks.
    let years = df.column("year")?.unique()?.sort(Default::default())?;
    println!("\nyears: {years:?}");
    println!("unique accounts: {}", df.column("account")?.n_unique()?);
    Ok(())
}

fn load_properties(prop_path: &Path) -> Result<Vec<Property>> {
    // Read everything as String for full parse control, filtering on the
    // categorical columns lazily so the 1.1 GB scan stays cheap.
    let mut zoning_filter: Option<Expr> = None;
    for z in LOW_DENSITY_ZONES {
        let e = col("Zoning").eq(lit(*z));
        zoning_filter = Some(match zoning_filter {
            Some(prev) => prev.or(e),
            None => e,
        });
    }

    let df = LazyCsvReader::new(PlRefPath::new(prop_path.to_str().context("non-utf8 path")?))
        .with_has_header(true)
        .with_infer_schema_length(Some(0))
        .finish()?
        .filter(col("Assessment Class 1").eq(lit("RESIDENTIAL")))
        .filter(zoning_filter.expect("at least one zone"))
        .select([
            col("Account Number"),
            col("Assessment Year"),
            col("House Number"),
            col("Street Name"),
            col("Latitude"),
            col("Longitude"),
            col("Neighbourhood"),
            col("Actual Year Built"),
            col("Garage"),
            col("Zoning"),
            col("Lot Size"),
            col("Assessed Value"),
        ])
        .with_streaming(true)
        .collect()?;

    let account = col_str(&df, "Account Number")?;
    let year = col_str(&df, "Assessment Year")?;
    let house = col_str(&df, "House Number")?;
    let street = col_str(&df, "Street Name")?;
    let lat = col_str(&df, "Latitude")?;
    let lon = col_str(&df, "Longitude")?;
    let nbhd = col_str(&df, "Neighbourhood")?;
    let built = col_str(&df, "Actual Year Built")?;
    let garage = col_str(&df, "Garage")?;
    let zoning = col_str(&df, "Zoning")?;
    let lot = col_str(&df, "Lot Size")?;
    let value = col_str(&df, "Assessed Value")?;

    let mut out = Vec::with_capacity(df.height());
    for i in 0..df.height() {
        let (Some(year), Some(lat), Some(lon)) = (
            year.get(i).and_then(|s| s.trim().parse::<i32>().ok()),
            lat.get(i).and_then(parse_num),
            lon.get(i).and_then(parse_num),
        ) else {
            continue;
        };
        let Some(value) = value.get(i).and_then(parse_num) else {
            continue;
        };
        let Some(lot_size) = lot.get(i).and_then(parse_num) else {
            continue;
        };
        let Some(year_built) = built.get(i).and_then(|s| s.trim().parse::<i32>().ok()) else {
            continue;
        };
        // Drop degenerate rows: condos with no parcel, junk values, bad years.
        if value <= 0.0 || lot_size <= 0.0 || !(1800..=year).contains(&year_built) {
            continue;
        }
        let Ok(ll) = LatLng::new(lat, lon) else {
            continue;
        };
        let addr = format!(
            "{} {}",
            house.get(i).unwrap_or("").trim(),
            street.get(i).unwrap_or("").trim()
        );
        out.push(Property {
            account: account.get(i).unwrap_or("").to_string(),
            address: crate::features::normalize_address(&addr),
            year,
            lat,
            lon,
            xy: project(lat, lon),
            assessed_value: value,
            age: year - year_built,
            lot_size,
            garage: garage
                .get(i)
                .map(|s| s.eq_ignore_ascii_case("Y"))
                .unwrap_or(false),
            zoning: zoning.get(i).unwrap_or("").to_string(),
            neighbourhood: nbhd.get(i).unwrap_or("").to_string(),
            h3: u64::from(ll.to_cell(H3_RES)),
        });
    }
    Ok(out)
}

struct ContextFeatures {
    park_dist_m: f64,
    park_count: u32,
    park_area: f64,
    crime_count: u32,
    crime_violent: u32,
    bylaw_count: u32,
    permit_count: u32,
    permit_value: f64,
}

fn compute_context(
    p: &Property,
    parks: &PointIndex<f64>,
    crime: &PointIndex<bool>,
    bylaw: &PointIndex<()>,
    permits: &PointIndex<(i32, f64)>,
) -> ContextFeatures {
    let mut park_count = 0;
    let mut park_area = 0.0;
    for area in parks.within(&p.xy, CONTEXT_RADIUS_M) {
        park_count += 1;
        park_area += *area;
    }

    let mut crime_count = 0;
    let mut crime_violent = 0;
    for violent in crime.within(&p.xy, CONTEXT_RADIUS_M) {
        crime_count += 1;
        if *violent {
            crime_violent += 1;
        }
    }

    let bylaw_count = bylaw.within(&p.xy, CONTEXT_RADIUS_M).count() as u32;

    let window_lo = p.year - PERMIT_WINDOW_YEARS + 1;
    let mut permit_count = 0;
    let mut permit_value = 0.0;
    for (yr, val) in permits.within(&p.xy, CONTEXT_RADIUS_M) {
        if (window_lo..=p.year).contains(yr) {
            permit_count += 1;
            permit_value += *val;
        }
    }

    ContextFeatures {
        park_dist_m: parks.nearest_dist(&p.xy).unwrap_or(f64::NAN),
        park_count,
        park_area,
        crime_count,
        crime_violent,
        bylaw_count,
        permit_count,
        permit_value,
    }
}

fn write_parquet(props: &[Property], feats: &[ContextFeatures], output: &Path) -> Result<()> {
    let mut df = df![
        "account"        => props.iter().map(|p| p.account.as_str()).collect::<Vec<_>>(),
        "address"        => props.iter().map(|p| p.address.as_str()).collect::<Vec<_>>(),
        "year"           => props.iter().map(|p| p.year).collect::<Vec<_>>(),
        "lat"            => props.iter().map(|p| p.lat).collect::<Vec<_>>(),
        "lon"            => props.iter().map(|p| p.lon).collect::<Vec<_>>(),
        "assessed_value" => props.iter().map(|p| p.assessed_value).collect::<Vec<_>>(),
        "log_value"      => props.iter().map(|p| p.assessed_value.ln()).collect::<Vec<_>>(),
        "age"            => props.iter().map(|p| p.age).collect::<Vec<_>>(),
        "lot_size"       => props.iter().map(|p| p.lot_size).collect::<Vec<_>>(),
        "log_lot_size"   => props.iter().map(|p| p.lot_size.ln()).collect::<Vec<_>>(),
        "garage"         => props.iter().map(|p| p.garage).collect::<Vec<_>>(),
        "zoning"         => props.iter().map(|p| p.zoning.as_str()).collect::<Vec<_>>(),
        "neighbourhood"  => props.iter().map(|p| p.neighbourhood.as_str()).collect::<Vec<_>>(),
        "h3_8"           => props.iter().map(|p| p.h3).collect::<Vec<_>>(),
        "park_dist_m"    => feats.iter().map(|f| f.park_dist_m).collect::<Vec<_>>(),
        "park_count_1km" => feats.iter().map(|f| f.park_count).collect::<Vec<_>>(),
        "park_area_1km"  => feats.iter().map(|f| f.park_area).collect::<Vec<_>>(),
        "crime_count_1km"   => feats.iter().map(|f| f.crime_count).collect::<Vec<_>>(),
        "crime_violent_1km" => feats.iter().map(|f| f.crime_violent).collect::<Vec<_>>(),
        "bylaw_count_1km"   => feats.iter().map(|f| f.bylaw_count).collect::<Vec<_>>(),
        "permit_count_3yr_1km" => feats.iter().map(|f| f.permit_count).collect::<Vec<_>>(),
        "permit_value_3yr_1km" => feats.iter().map(|f| f.permit_value).collect::<Vec<_>>(),
    ]?;

    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let file =
        std::fs::File::create(output).with_context(|| format!("creating {}", output.display()))?;
    ParquetWriter::new(file).finish(&mut df)?;
    Ok(())
}
