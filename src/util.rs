//! Small shared primitives: spatial projection, deterministic jitter, and a
//! dependency-free RNG, reused across preprocessing, inference, eval and plots.

/// Mean Earth radius (metres).
pub const EARTH_R_M: f64 = 6_371_000.0;

/// Local equirectangular projection of `(lat, lon)` to metres about
/// `(lat0, lon0)`. Accurate to well under a metre at city scale, so a plain
/// Euclidean KD-tree / distance is fine.
pub fn project(lat: f64, lon: f64, lat0: f64, lon0: f64) -> [f64; 2] {
    [
        EARTH_R_M * lat0.to_radians().cos() * (lon - lon0).to_radians(),
        EARTH_R_M * (lat - lat0).to_radians(),
    ]
}

/// Deterministic sub-metre jitter (splitmix64) keyed on `seed`. Many city events
/// share an exact geocode; jitter keeps KD-tree tie-buckets from overflowing and
/// is far below the km-scale queries.
pub fn jitter(seed: u64) -> [f64; 2] {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let a = (z & 0xFFFF_FFFF) as f64 / u32::MAX as f64 - 0.5;
    let b = ((z >> 32) & 0xFFFF_FFFF) as f64 / u32::MAX as f64 - 0.5;
    [a, b]
}

/// Minimal xorshift64 RNG — avoids a dependency for index sampling.
pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}
