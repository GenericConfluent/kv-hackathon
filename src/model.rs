//! The Siamese value/embedding tower.
//!
//! A shared encoder maps one property to a `phi_dim` embedding φ; a linear head
//! projects φ to a scalar latent log-value `g`. The pairwise prediction is
//! `g(A) - g(B)`, which is antisymmetric and transitive by construction. φ (the
//! penultimate layer) is the comparable / similarity space used at inference.

use tch::{
    Tensor,
    nn::{self, Module},
};

use crate::features::FeatureSpec;

/// Categorical embedding dimensions.
const ZONING_DIM: i64 = 4;
const NBHD_DIM: i64 = 16;
const H3_DIM: i64 = 16;
const HIDDEN: i64 = 128;
pub const PHI_DIM: i64 = 64;
const DROPOUT: f64 = 0.1;
/// Auxiliary trend targets read off φ: (idiosyncratic appreciation, volatility).
pub const TREND_DIM: i64 = 2;

pub struct Tower {
    zoning: nn::Embedding,
    nbhd: nn::Embedding,
    h3: nn::Embedding,
    l1: nn::Linear,
    l2: nn::Linear,
    proj: nn::Linear,
    head: nn::Linear,
    trend: nn::Linear,
}

impl Tower {
    pub fn new(vs: &nn::Path, spec: &FeatureSpec) -> Self {
        let ed = Default::default();
        let zoning = nn::embedding(vs / "zoning_emb", spec.n_zoning(), ZONING_DIM, ed);
        let nbhd = nn::embedding(vs / "nbhd_emb", spec.n_nbhd(), NBHD_DIM, ed);
        let h3 = nn::embedding(vs / "h3_emb", spec.n_h3(), H3_DIM, ed);

        let trunk_in = spec.cont_dim() + spec.fourier_dim() + ZONING_DIM + NBHD_DIM + H3_DIM;
        let ld = Default::default();
        let l1 = nn::linear(vs / "l1", trunk_in, HIDDEN, ld);
        let l2 = nn::linear(vs / "l2", HIDDEN, HIDDEN, ld);
        let proj = nn::linear(vs / "proj", HIDDEN, PHI_DIM, ld);
        let head = nn::linear(vs / "head", PHI_DIM, 1, ld);
        let trend = nn::linear(vs / "trend", PHI_DIM, TREND_DIM, ld);
        Self {
            zoning,
            nbhd,
            h3,
            l1,
            l2,
            proj,
            head,
            trend,
        }
    }

    /// Embedding φ for a batch. `train` toggles dropout.
    pub fn phi(
        &self,
        cont: &Tensor,
        fourier: &Tensor,
        zoning: &Tensor,
        nbhd: &Tensor,
        h3: &Tensor,
        train: bool,
    ) -> Tensor {
        let z = self.zoning.forward(zoning);
        let n = self.nbhd.forward(nbhd);
        let h = self.h3.forward(h3);
        let x = Tensor::cat(&[cont, fourier, &z, &n, &h], 1);
        let x = self.l1.forward(&x).relu().dropout(DROPOUT, train);
        let x = self.l2.forward(&x).relu().dropout(DROPOUT, train);
        self.proj.forward(&x)
    }

    /// Scalar latent log-value `g` for a batch, shape `[B]`.
    pub fn score(
        &self,
        cont: &Tensor,
        fourier: &Tensor,
        zoning: &Tensor,
        nbhd: &Tensor,
        h3: &Tensor,
        train: bool,
    ) -> Tensor {
        let phi = self.phi(cont, fourier, zoning, nbhd, h3, train);
        self.head.forward(&phi).squeeze_dim(-1)
    }

    /// Auxiliary trend prediction from φ, shape `[B, TREND_DIM]`. Supervised by
    /// per-property dynamics (appreciation, volatility) to shape φ's off-value
    /// directions — only used during training.
    pub fn trend(
        &self,
        cont: &Tensor,
        fourier: &Tensor,
        zoning: &Tensor,
        nbhd: &Tensor,
        h3: &Tensor,
        train: bool,
    ) -> Tensor {
        let phi = self.phi(cont, fourier, zoning, nbhd, h3, train);
        self.trend.forward(&phi)
    }
}
