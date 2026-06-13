# Sam?
No Sam.

# Setup
The project uses [PyTorch](https://pytorch.org/) 2.11.0, ensure your system install matches or download the 
libraries and override `LIBTORCH`/`LD_LIBRARY_PATH` as needed.
```bash
wget https://download.pytorch.org/libtorch/cu129/libtorch-shared-with-deps-2.11.0%2Bcu129.zip
unzip libtorch-*.zip          # -> ./libtorch
# Or use the ./run.sh wrapper
export LIBTORCH="$PWD/libtorch"
export LD_LIBRARY_PATH="$LIBTORCH/lib:$LD_LIBRARY_PATH"
```

# Data

The smaller raw city CSVs in `data/` are versioned here via [Git LFS](https://git-lfs.github.com/)
(run `git lfs install` once, then a normal `git clone`/`git pull` fetches them).

The historical property assessment dataset is too large for GitHub (~1.1 GB), so
it is **not** in the repo. Download it and place it at
`data/Property_Assessment_Data_(Historical)_20260609.csv`:

  https://data.edmonton.ca/City-Administration/Property-Assessment-Data-Historical-/qi6a-xuwt/about_data

# Pipeline

Each ML stage is a CLI subcommand. Use `./run.sh`, which sets `LIBTORCH` and
force-loads the CUDA backend (tch otherwise drops it and falls back to CPU):

```bash
./run.sh preprocess              # raw city CSVs -> data/processed.parquet
./run.sh stats                   # summarise the processed parquet
./run.sh train --epochs 30                  # single tower -> weights.safetensors + .spec.json
./run.sh train --members 5 --epochs 25      # deep ensemble -> weights.{0..4}.safetensors
./run.sh infer <ACCOUNT>                     # value a property from its comparables
./run.sh plot                                # diagnostics -> plots/*.png
```

`preprocess` keeps detached / low-density residential (lot > 0, years
2012–2025) and attaches engineered "context" features per property-year: park
proximity/area, crime + violent-crime density, bylaw-complaint density, and a
trailing-3-year building-permit count/value (development signal) within 1 km.
Spatial queries use a local equirectangular projection + KD-tree; the region
embedding cell is H3 res 8. Output: ~2.44M rows.

Zoning spans Edmonton's 2024 bylaw overhaul: pre-2024 codes (RF1/RSL/RPL) plus
post-2024 successors (RS ≈ old RF1, RSF/RSM smaller-lot). The cohort widens
slightly at 2024, which shows up as a composition kink in the recovered price
level at 2024 (not real market movement) — for a clean cross-time index restrict
to a fixed sub-cohort (e.g. RS + RF1). The data has no 2026 (latest is 2025).

`train` fits the Siamese tower: a shared encoder (structural MLP + zoning/
neighbourhood/H3 embeddings + Fourier-encoded coords + context features) maps a
property to a 64-d embedding φ, and a linear head projects φ to a scalar latent
log-value `g`. Training regresses `g(A) - g(B)` against `log_value[A] -
log_value[B]` on pairs drawn from the **same assessment year** (so the price
level cancels and `g` is inflation-free). 90/10 train/val split keyed on account
hash. ~0.14 val log-ratio RMSE (~15% multiplicative error) — context-only, no
interior features. Weights save to safetensors; the fitted `FeatureSpec`
(normalization stats + vocabularies) saves alongside as `.spec.json` so
inference reproduces the transform exactly.

`infer` scores every property to its intrinsic log-value `g` and recovers the
per-year price level as the residual `level(t) = mean(log_value - g)` (the model
has no year input, so `g` is inflation-free and the level is what's left). To
value a query property it pulls spatial neighbours (haversine radius), ranks
them by distance in the embedding space φ, and aggregates an implied value from
each comp via `log v ≈ log v_B + (g_q - g_B) + (level(t_q) - level(t_B))` —
i.e. the comp's known value shifted by the intrinsic log-ratio and corrected for
inflation between years. Comps are weighted by embedding similarity and recency.

With a deep ensemble (`train --members K`) inference auto-discovers the members
and reports two distinct uncertainties: **comp spread** (disagreement among the
comparables) and **member spread** (epistemic — disagreement between ensemble
members), alongside the **support** count (comps within radius). The members are
diversified by weight-init seed and bagging (bootstrap-resampled training rows).
`g` is averaged across members (it's identified up to one global additive
constant per member, which cancels in every difference used for valuation).

`plot` renders diagnostics to `plots/` with `plotters`: the recovered price-level
index, a spatial map of intrinsic value `g`, a centred residual map (where the
context-only model is spatially biased), and a 2-D PCA of the embedding φ
coloured by `g`.

```
./run.sh infer 1477850                          # by account number
./run.sh infer --address "10821 150 STREET NW"  # by address (resolved to an account)
./run.sh infer 1477850 --year 2019 --k 15 --radius-km 1.5
```

Address matching is case- and whitespace-insensitive (`House Number` +
`Street Name`, normalized). It resolves to an account; everything downstream is
account-based.

# Mess of my initial thoughts 

The fundamental assumption underlying the comparables approach is that
properties with similar characteristics should be priced similarly.

What we really want from this hackathon project is a way to consistently
compare properties and understand how the various factors were thought about
when making the pricing assessement as well as the variability in that
assessment.

The problem is similar to query-document scoring in search and retrieval in a sense.
The most naive way to go about this is some similarity function. Cosine, Jaquart?

Should I expect features to corellate linearly within this domain? No. I expect
some features are likely convex "there is a balance to this attribute that most
prefer".

I should expect at least some discreet features (property class seems like
useful information)

Goodbye clustering, would fail in a--actually I guess I could linearize then
cluster...maybe it could be helpful. But this cannot be the top level reasoning
mechanism in my system.

LLM. Is property data sensitive? I would assume there is a reason we are being
given synthetic data. I will rule out lack of data (if there is a lack of data
there is no way I have useful synthetic data anyways) The data being sensitive
is the only reason I can think of. Either way that means the only thing I want
to use the clankers for is extracting data from plaintext, or for
explainability (bolt it onto a trained network), . I guess I could run my own
LLAMA 3 instance. I could probably fine tune with some extra credits I have on
vast.ai

Training a NN is the easy thing to do. I basically just need to train a scoring
function. I should avoid training to predict the actual property price; I
expect the dataset only includes property information, that leaves out alot of
important features that greatly impact price. I reduce the amount of concept shift
I need to worry about by predicting similarity. (That means I need a new constructed
feature for similarity, I can just use sale price for that, if sales happened in 
different years I'll need to account for inflation.) The most liable concepts
to concept shift are the tangible ones, in my case I may have a location concept,
that will be my biggest issue.

I don't expect I'll have more than 20 features.
