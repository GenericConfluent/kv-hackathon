#set page(margin: 2.4cm, numbering: "1", fill: rgb("#12141c"))
#set text(font: "New Computer Modern", size: 10.5pt, fill: rgb("#d2d4de"))
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.")
#show heading.where(level: 1): set block(above: 1.4em, below: 0.8em)
#show link: set text(fill: rgb("#6f9eff"))
#show link: underline.with(stroke: 0.5pt + rgb("#6f9eff"), offset: 2pt)

#align(center)[
  #text(17pt, weight: "bold")[Residential Property Valuation & Comparables]
  #v(0.3em)
  #text(10.5pt)[A Siamese log-ratio pipeline in Rust (`tch-rs`, `polars`, `plotters`)]
]

#v(1em)

= LLM Use
Absolutely. All the code is generated (translated may also be an appropriate
word) by Claude. The bulk of the architecture was dictated by myself and my
intuitions and Claude presented me with existing techniques and options to apply
when I ran into obstacles (e.g. converting the property coords into the
frequency domain and using H3 tiles were not methods I had been previously
exposed to). I wrote the bulk of this document except the Dataset section.

= Project Scope

The Hackathon requested an "AI agent that, given a subject property, retrieves
and ranks comparable properties to support a valuation estimate — and explains
its reasoning." I did not build an AI agent, and I did not intend to. (Though, I guess
that could be debated depending on which definition of AI agent is used.)

My own evaluation of my project is that it is nowhere near automating
comparables analysis. Though it provides a very quick initial comparables
assessment. At best it can be used as a filter step to narrow down the search
space for comparables to a manageable subset for a bulkier more powerful
analysis engine (perhaps taking an intersection with actual sales data).
Nevertheless it was still a fun exercise.

== The project does NOT:

*Scrape data.* Scouring the web for useful data and processing it into a uniform
format for decision making was out of scope. MLS data is private in Canada, and
publicly available transactions are against TOS to scrape.

*Use an LLM as a decision maker.* In addition to being slow and expensive, LLMs
include a whole host of useful learned biases that can be used for decision
making and evaluation. Unfortunately they also include many learned biases that
can be harmful to decision making.

*Handle Property Usages.* I restricted myself to residential properties to allow
myself to better explore the effects of "context" on property prices. As soon as
the usage is allowed to vary context becomes more volatile and unruly in
interpretation and more judgement is needed.

== The project DOES:

*Find Comparables for Residential Properties in Edmonton, Alberta.* Returns a
list of comparable properties considering the similarity to some query we want
to value and predict the target value in light of the comparables.

That's it. I ignored everything else to focus on the core of the problem and get
it to as high of a standard as possible within my 12-hour timeline. I
deliberately restrict comparable finding to within a single city. This sidesteps
two problems at once:

1. *Data sparsity*: The model surface is only densely sampled where properties actually exist, and stretching it across cities would force the encoder to interpolate over regions it has never seen. Additionally, I wanted to primarily do a context based valuation. Getting a sufficient amount of reasonably accurate detailed data is troublesome enough for one city; adding more cities requires either taking the intersection of data fields across cities (tossing a lot of useful info) or dealing with missing data.

2. *Out-of-bounds context*: cross-city valuation drags in factors that have no analogue inside a single market --- distance to the ocean, commute and travel geography, regional cost-of-living and labour effects. By staying intra-city these confounders are held effectively constant and drop out of the comparison entirely, so the model can spend its capacity on the structural and locational signal that actually distinguishes nearby homes.

*What we exclude.* The features are *context-only* — structure (age, lot size,
garage), zoning, neighbourhood / H3 cell, coordinates, and engineered
surroundings (parks, crime, permits). We do not use interior condition or sale
prices (the latter are not public in Canada), and we make no attempt to model
cross-time market movement beyond the recoverable per-year level. This bounds the
problem to one the available data can actually support.

= Problem Definition

We have a set of properties with some set of features and an assumption that
"similar" features imply "similar" values. We are tasked with finding and
ranking properties based on their similarity to a given query property for the
purpose of estimating the target property value.

The above problem is actually a broadening of the standard ranked retrieval problem faced
by information retrieval systems.

The task is then the same as in standard ranked retrieval: define a scoring function with nice
properties we can use to compare our documents and query in some appropriate space.

= Dataset
We use the city of #link("https://opendataedmonton.ca/")[Edmonton open data],
specifically five public tables. The historical *property assessment roll* is the
spine — one row per (account, year) — and the other four are geospatial event /
polygon layers that get reduced to per-property *context features* by a fixed
1 km radius query against a projected KD-tree (permits additionally use a trailing
3-year window). Below are five-row previews of each raw source (selected columns),
followed by the processed feature table that the model actually consumes.

#set table(inset: (x: 5pt, y: 3pt), stroke: 0.4pt + luma(170), align: left + horizon)
#show table.cell.where(y: 0): strong
#show table: set text(7.8pt)
#show figure.caption: set text(9pt)

*Property assessment roll* (21 cols). Detached/low-density residential is selected
by `Assessment Class 1 = RESIDENTIAL` and a low-density zoning whitelist (RF1, RSL,
RPL and their 2024-bylaw successors RS, RSF, RSM); rows with non-positive value or
lot size, or implausible build years, are dropped. The RF2 rows shown here are
filtered out downstream.

#figure(
  table(
    columns: 9,
    table.header([Account], [Year], [Address], [Neighbourhood], [Built], [Garage], [Zoning], [Lot m²], [Assessed]),
    [1477850], [2013], [10821 150 STREET NW], [HIGH PARK], [1955], [Y], [RF1], [681.12], [\$269,500],
    [1457944], [2014], [10605 153 STREET NW], [CANORA], [1952], [N], [RF2], [688.10], [\$201,000],
    [1470426], [2021], [10505 151 STREET NW], [CANORA], [1979], [Y], [RF2], [931.36], [\$680,000],
    [1453638], [2019], [10644 153 STREET NW], [CANORA], [1975], [Y], [RF2], [343.69], [\$276,500],
    [1469790], [2013], [10616 150 STREET NW], [CANORA], [1949], [Y], [RF2], [686.91], [\$214,500],
  ),
  caption: [Property assessment data — structure, zoning, lot, and the assessed-value target.],
)

*Crime occurrences* (8 cols). Point events in Web Mercator (EPSG:3857); we reproject
`x`/`y` back to WGS84 and tag each as violent or not from `Occurrence_Category`.

#figure(
  table(
    columns: 5,
    table.header([Category], [Occurrence Group], [Type Group], [Intersection], [Date Reported]),
    [Non-Violent], [Abandoned/Recovered/Seized Vehicles], [Recovered Motor Vehicle], [76 AV/GATEWAY BV], [2026/05/08],
    [Violent], [Personal Violence], [Assault], [102 ST/106 AV], [2026/02/08],
    [Disorder], [Provincial Statute Violations], [Intoxicated Person], [124 AV/149 ST], [2026/02/08],
    [Non-Violent], [Property], [Theft Over \$5000], [103 AV/105 ST], [2026/02/07],
    [Non-Violent], [Abandoned/Recovered/Seized Vehicles], [Recovered Motor Vehicle], [104 ST/107 AV], [2026/02/08],
  ),
  caption: [Crime data — geocoded at intersections; aggregated to a 1 km density and a violent subcount.],
)

*Building permits* (25 cols). The development / gentrification signal; we use
`YEAR` and `CONSTRUCTION_VALUE` over a trailing 3-year window. Coordinates are
sometimes blank (older or address-only rows are skipped).

#figure(
  table(
    columns: 6,
    table.header([Permit Date], [Year], [Job Category], [Work Type], [Constr. Value], [Neighbourhood]),
    [2023-06-27], [2023], [Commercial Final], [(99) Demolition], [\$58,131], [MCINTYRE INDUSTRIAL],
    [2019-02-28], [2019], [Single, Semi-detached & Rowhousing], [(01) Building - New], [\$822,135], [RUTHERFORD],
    [2013-06-19], [2013], [Commercial Final], [(03) Interior Alterations], [\$50,000], [BARANOW],
    [2025-05-30], [2025], [Commercial Final], [(99) Demolition], [\$8,000], [WINTERBURN IND. E],
    [2025-11-13], [2025], [Commercial Final], [(01) New], [\$350,000], [HILLVIEW],
  ),
  caption: [General building permits — recent local construction count and total value within 1 km.],
)

*Parks* (11 cols). Polygon centroids with area; we use the area and centroid to
build a nearest-park distance plus a 1 km park count and total area.

#figure(
  table(
    columns: 6,
    table.header([Name], [Status], [Class], [Area m²], [Lon], [Lat]),
    [Sherwood Park 1], [Active], [Pocket Park], [3,200], [-113.57979], [53.52864],
    [Ottewell Park], [Active], [School and Community Park], [83,712], [-113.42775], [53.53128],
    [Eastwood Park 1], [Active], [Pocket Park], [532], [-113.46204], [53.57278],
    [Delwood Park], [Active], [School and Community Park], [77,584], [-113.45755], [53.59580],
    [Summerside Park 6], [Active], [Pocket Park], [22,153], [-113.44551], [53.41251],
  ),
  caption: [Park data — greenspace proximity and density (nearest-park distance, 1 km count/area).],
)

*Bylaw complaints* (16 cols). A second nuisance / disorder layer; reduced to a
1 km complaint count. Neighbourhood is frequently null but the coordinates are clean.

#figure(
  table(
    columns: 6,
    table.header([Year], [Complaint Category], [Type of Complaint], [Neighbourhood], [Lat], [Lon]),
    [2017], [Other], [General], [Downtown], [53.544595], [-113.497389],
    [2025], [Other], [Obstruction], [—], [53.508372], [-113.503509],
    [2013], [Other], [Dumping on Private Property], [—], [53.567262], [-113.427655],
    [2017], [Property - Nuisance], [Weeds], [Kilkenny], [53.609972], [-113.454299],
    [2020], [Other], [Waste], [Laurel], [53.451946], [-113.392716],
  ),
  caption: [Bylaw complaint details — local nuisance pressure as a 1 km complaint density.],
)

*Processed feature table.* Joining the assessment spine to the four context layers
yields a single cached parquet of #text(weight: "bold")[2,438,560] property-year
rows over 2012–2025 (239,975 distinct accounts), 22 columns wide. The five rows
below are the head of `processed.parquet` (identity columns `account`/`address`/
`lat`/`lon`/`h3_8` and the redundant `assessed_value`/`lot_size` omitted for width;
`garage` shown as T). Standardization, the `log1p` of the skewed count features,
and the Fourier coordinate encoding are applied at train time from a spec fit on
the training split — these are the raw stored values.

#figure(
  table(
    columns: 13,
    table.header(
      [Year],
      [log\_val],
      [Age],
      [log\_lot],
      [Gar],
      [Zone],
      [park\_dist],
      [park\_cnt],
      [crime\_cnt],
      [crime\_viol],
      [bylaw\_cnt],
      [permit\_cnt],
      [permit\_val],
    ),
    [2013], [12.504], [58], [6.524], [T], [RF1], [91.2], [9], [382], [40], [9822], [230], [2.30e7],
    [2014], [12.543], [34], [6.533], [T], [RF1], [273.3], [11], [427], [45], [11264], [294], [1.67e7],
    [2015], [12.732], [56], [6.532], [T], [RF1], [406.6], [12], [341], [42], [9706], [263], [1.65e7],
    [2019], [12.671], [64], [6.533], [T], [RF1], [326.5], [9], [419], [44], [10382], [341], [4.07e7],
    [2013], [12.413], [61], [6.533], [T], [RF1], [418.8], [12], [408], [43], [9815], [220], [1.26e7],
  ),
  caption: [Processed features (head of `processed.parquet`): structural columns, the `log_value`
    target, and the engineered 1 km context densities (`park_*`, `crime_*`, `bylaw_count`,
    `permit_*_3yr`). park\_dist in metres, permit\_val in dollars.],
)

= Architecture
We can bake in the comparable estimation logic since its structure is already
clear. For some query property $q$ and a set of comparable properties $cal(P)$,
each comparable $p$ casts a vote for $q$'s value: take $p$'s own value and shift
it by the estimated value ratio $v(q)\/v(p)$, correcting for inflation between
the two assessment years:
$
  hat(v)_p (q) = v(p) dot underbrace(exp(g(q) - g(p)), v(q)\/v(p)) dot underbrace(exp(ell(t_q) - ell(t_p)), "inflation")
$

where $g$ is a learned intrinsic log-value (derived in the next section) and
$ell(t)$ is the recovered market level for year $t$, so the inflation factor
cancels when $t_p = t_q$ and otherwise rescales the comparable to the query's
year.

We then aggregate the per-comparable votes as a weighted average *in log space*
--- i.e. a weighted geometric mean of the $hat(v)_p (q)$. This is the natural
mean for our log-additive value model and keeps aggregation on the same scale as
the training loss:
$
  log hat(v)(q) = sum_(p in cal(P)) w(p, q) dot [ log v(p) + (g(q) - g(p)) + (ell(t_q) - ell(t_p)) ]
$

with weights normalised to $sum_(p in cal(P)) w(p, q) = 1$ and
$w(p, q) prop "sim"(p, q) dot "rec"(p, q)$. The similarity weight
$"sim"(p, q) = exp(-d_phi (p, q)^2 \/ tau)$ is an exponential kernel on the
embedding distance $d_phi$ (with $tau$ the mean squared $phi$-distance over the
retrieved set), and $"rec"(p, q) = exp(-|t_q - t_p| \/ 3)$ down-weights stale
comparables.

So we still need two things: a way to estimate the ratio through $g$, and a space
$phi$ in which to measure comparable similarity. $phi$ is the last hidden layer of
the property encoder --- we encode $q$ and each candidate $p$ and rank
comparables by L2 distance in $phi$. There is a bit of thought behind the
estimator $g$, so I'll walk through the primary network target now.

== The Primary Network Target
Predicting price directly is a bad idea for three main reasons:
1. The whole point of comparables is to end up with a justification for a valuation (I think?)
2. Price level changes over time, though "intrinsic value" does not.
3. Heteroscedasticity of price (the variance increases as price increases which leads to a heavier weighting on the loss of high valued properties).

The other problem on our hands is that the single scalar price is not a very
good way to compare the similarity of properties. What scoring function should
we use? And what properties would make it nice? The natural feature to use in
this context *is* "value." But what we mean by similar in the context of
comparable finding is "of equivalent value in the same sense" since we are
trying to estimate the value of a property given the values of others (partly so
that the other properties may be used as evidence of the value target property).
That "same sense" is why we need ML: the \$500k downtown condo and \$500k
bungalow in the suburbs have the same value, but they don't serve as sufficient
evidence for the value of each other.

Simultaneously comparing the raw features is also likely not what we want
because it would be including an inductive bias that the features are all of
equal importance.

We can address our first two issues by predicting relative price between two
properties $A$ and $B$:

$
  f(A, B) := v_A / v_B
$

and it also allows us to use a broader range of properties as comparables
because we no longer need to limit ourselves to properties which are "exactly
the same" since we quantify what the discrepancy is worth.

We still need to do some inflation handling multiplying out by the relative inflation
between the time the value of A, and the value of B were measured but when they were
measured at the same inflation is nicely canceled.

Though the target can still be improved to address the third issue. To reduce the domination
of error by high-value properties we can take the log:

$
  f(A, B) := log(v_A) - log(v_B)
$

The last thing we can do to make the target easier is to bake in our assumptions
of the form of the function. The above implies that the relative value needs to
be additive ($f(A, C) = f(A, B) + f(B, C)$ we want consistency between our
relative valuations), and its easier to just have that be an inductive bias than
a learned property. Note that additivity also guarantees antisymmetry ($f(A, B)
= -f(B, A)$, value of A to B is inverse of B to A in whatever algebraic
structure) which is another property we would expect.

So rather than learning the difference $f$ directly we learn an "intrinsic
log-value" $g$ per property and read the pairwise prediction off it as $f(A, B) =
g(A) - g(B)$. The picture this implies is that an observed log price decomposes
into a property-intrinsic term, a market level shared by everything assessed in
the same year, and an idiosyncratic residual:

$
  log v_A = underbrace(g(A), "intrinsic") + underbrace(ell(t_A), "year level") + underbrace(epsilon_A, "residual")
$

where $t_A$ is $A$'s assessment year. Because $ell$ depends only on the year, any
two properties assessed in the same year share it exactly, so it cancels in the
difference and leaves only intrinsic value plus irreducible noise:

$
  log v_A - log v_B = g(A) - g(B) + (epsilon_A - epsilon_B)
$

#figure(
  image("plots/price_level.svg", width: 80%),
  caption: [The recovered market level $ell(t)$ --- the mean of $log v - g$ within each year,
    indexed to the earliest year. The model is given no year input, yet reading off this residual
    reproduces a sensible Edmonton assessment trajectory, including the 2021 dip and the post-2024
    jump across the zoning-bylaw cohort break (vertical line). This is the term that cancels in
    same-year pairs and is added back as an inflation correction when comping across years.],
)

== Similarity Estimation

We use the last hidden layer states $phi$ to compare the similarity between
properties. Then we just need to figure out the metric to use for similarity
comparison. Options include cosine similarity, dot product, the L-norms, etc.

I went with the L2 norm, because of some trouble that comes up trying to use
a high dimensional vector to predict a single target value. $phi$ has dimension 64
but with a single target value to predict the model could end up only really needing
a single axis to perform the prediction--that is the actual span of $phi$ across the
data could be low rank.

It is not obvious that the representation learned by the model is actually useful
for similarity comparison. I did not have a list of sample properties to serve as
examples for similarity to the model.

Though when I inspected the rank of a large random set of $phi$ computed from a
large random set of properties I found that the resulting matrix was
surprisingly high rank: of the 64 dimensions, the participation ratio
$(sum sigma_i^2)^2 \/ sum sigma_i^4 approx 13$ and the entropy-effective rank
$exp(H(sigma^2)) approx 28$ (it takes 32 principal components to capture 90% of
the variance).

#figure(
  image("plots/phi_pca.svg", width: 82%),
  caption: [First two principal components of $phi$ over a random property sample, coloured by
    intrinsic log-value $g$. Value varies smoothly along the cloud --- so $g$ is one low-frequency
    direction of $phi$ --- but most of the spread is orthogonal to it. That off-value structure is
    exactly what lets $phi$ act as a comparison space rather than a one-dimensional value axis.],
)

That alone is not enough, we also want a decorrelated representation of
meaningful features. I asked Claude about some options to try to force a better
representation and it introduced me to VICReg (basically adding a regularization
term for variance, invariance, and covariance to ensure the dimensions are
decorrelated). The invariance constraint (temporal consistency) ended up being
useful for informing the model that between years the same property should have
a similar representation (properties ought to be their own comparables across
years maybe, hopefully). But it of course caused the collapse of a lot of the
representation. The other constraints ended up hurting model performance so they
were abandoned (they did make the representation basically full-rank but not
full of information that would be useful to a comparison).

In order to encourage a richer representation an auxiliary head was added to
predict two things off $phi$ (note these are defined at the account level and
not per year):

1. A property's *appreciation* (its year-over-year change in log-value, with that year's cross-sectional mean change subtracted out, so it is the property-specific drift rather than the market move)
2. *Volatility*. The year-level signal the primary log-ratio target deliberately cancels, so feeding it back through a side head injects gradient into $phi$'s off-value directions and help counteract the collapse from the invariance constraint.

The head is masked for properties with too little history to define the targets
and is dropped for inference.

== The Encoder

Both $g$ and $phi$ come out of one shared tower. The continuous features are
standardized (the skewed count-style context features get a $log(1 + x)$ first);
the two coordinates are expanded into a 42-dimensional Fourier feature (raw
lat/lon plus $sin$/$cos$ at ten octave frequencies per axis) so the network can
represent sharp spatial variation; and the three categoricals are embedded ---
zoning ($-> 4$), neighbourhood ($-> 16$), and H3 cell ($-> 16$). These are
concatenated and pushed through two width-128 ReLU layers with dropout 0.1, then
a linear projection to the embedding $phi in RR^64$. A final linear head maps
$phi -> g$. So $phi$ is literally the penultimate representation that the scalar
value head reads from, which is what makes it a defensible comparison space:
everything the model needs to judge value is, by construction, linearly decodable
from it. The suspect piece is wether or not those value judgement of done in
"similar sense."

== Uncertainty Estimation

To estimate uncertainty I trained a deep ensemble: five members, each with its
own weight initialisation and a bootstrap resample (bagging) of the training
rows, sharing one feature spec. At inference this yields two complementary
uncertainties rather than one.
1. *Epistemic*. Disagreement between members' point estimates over the same comparable set when data is sparse and the members extrapolate differently it ought to grow.
2. *Aleatoric*. The weighted spread of the implied values *across the comparables* within a single estimate which should grow when the chosen comps disagree about the query.

Both are reported and combined in quadrature for a total predictive $1 sigma$
band, and surface the raw comparable-count support alongside, so that confident
agreement in a data-sparse region is not mistaken for a trustworthy estimate.
This does linearly increase inference time, but the uncertainty is valuable for
understanding risk and, in a full agentic system, for allocating further
reasoning resources to the queries that warrant them.

= Evaluation

There is no ground-truth "comparability" label, so I score the embedding by the
proxies a good comparison space must satisfy, all leave-one-out on held-out query
properties (a 90/10 train/val split keyed on a hash of the account number, so
every year of a property lands on the same side and retrieval never sees the
query's own account). Retrieval uses a single member's $phi$; the four spaces
compared are the learned embedding, the standardized raw continuous features,
nearest-by-distance (the spatial prefilter alone), and random comps within
radius (the floor). Each query predicts its value as the level-adjusted mean of
its $k = 10$ nearest neighbours under that space --- a deliberately
weight-free rule, so only *which* neighbours a space selects is being tested.

#figure(
  table(
    columns: 4,
    table.header([space], [value MAE (log)], [typical error], [rank-ρ]),
    [`phi` (learned)], [0.0752], [7.8%], [0.457],
    [raw features], [0.0749], [7.8%], [0.227],
    [spatial only], [0.1028], [10.8%], [0.107],
    [random], [0.1699], [18.5%], [—],
  ),
  caption: [Comp-valuation quality over 1,503 held-out queries (k = 10, 2 km radius,
    ~79k candidates/query). rank-ρ is the per-query Spearman correlation between a
    candidate's distance in the space and its true level-adjusted value gap --- how
    well the space *orders* candidates by comp quality.],
)

Two things stand out. On the value MAE the learned $phi$ (7.8%) essentially ties
the standardized raw features and both clearly beat spatial-only (10.8%) and
random (18.5%) --- unsurprising, since the raw features are exactly the
standardized signal value was regressed on, so a plain mean over them is already
a strong predictor. Where $phi$ pulls decisively ahead is *ordering*: its
rank-ρ of 0.46 (vs 0.23 raw, 0.11 spatial) means $phi$-distance tracks how good
a comparable a candidate actually is, which is the property we care about for
retrieval, not just the averaged value. On non-value coherence the $phi$
neighbours also share the query's neighbourhood 99.6% of the time and its zoning
91% (the best of any space), while the raw-feature space gets age and lot size
closer simply because it indexes on them directly. Finally, two independently
trained members agree on about 45% of their top-10 sets (mean Jaccard 0.45), so
the ranking is reproducible well above chance but still carries a per-seed
component --- one reason the ensemble matters.

#figure(
  grid(
    columns: (1fr, 1fr),
    column-gutter: 6pt,
    image("plots/value_map_2025.svg", width: 100%),
    image("plots/residual_map_2025.svg", width: 100%),
  ),
  caption: [Spatial sanity check for 2025. *Left*: intrinsic log-value $g$ per property --- smooth,
    neighbourhood-coherent gradients, as a sensible value surface should have. *Right*: the leftover
    residual $log v - g - ell(t)$, which is small (faint) and spatially unstructured --- the
    intrinsic term plus the per-year level together absorb essentially all of the systematic signal,
    leaving only noise.],
)

= Limitations and Extensions

*Poor Value Estimation.* The model estimates property values not by sale prices
which are what we want to predict, but by tax-assessed value. Some fine tuning
on a dataset of actual sale prices would likely yield better value estimates.
Again since I was not able to procure any actual sale price data I was not able
to tune the model myself. But I did look at some actual sale data and the
predictions of the model and I found that the model consistently under-estimates
the property values (of all the predictions I ran only one output ended up over
estimating the value on a low valued property).

*Broaden Context.* The model could be extended to find comparables within
different cities by simply training on city specific data. But as it is it would
not be able to find comparables between different cities because it has no
mechanism for quantifying the similarity/difference in the environment of
different cities.

*Mediocre Similarity Space.* The similarity space is reasonable but not
exceptional. As the evaluation shows, it orders comparables better than the
raw-feature or spatial baselines (rank-ρ 0.46) and keeps neighbours within the
query's neighbourhood and zoning, but it does not actually beat a plain
raw-feature mean on recovered value, and it leans heavily on value- and
location-similarity. That is about what one would expect from a system that
primarily relies on context features rather than property features, and the
moderate cross-member agreement (Jaccard 0.45) says the ranking is only partly
seed-stable.

A richer space could perhaps be trained if there was a comparables dataset
available so a loss term could be added to ensure comparables are near together
and "anti-comparables" are far apart. An LLMs baked in biases could be leveraged
to assemble this in a cost-efficient way.

*Data Limitation.* Ideally the model should be able to use the data that is
available for decision making, and there was some data I did not include in the
training set (schools, workplaces, etc). Flexible context analysis and missing
data imputation with scalar fields using Google Places API to extend inference
to additional cities and allow a variable sized information input to the model.

*Address Resolution.* Address resolution to account number is just done
basically by a DB lookup. A more user-friendly and sophisticated approach would be
to use a geocoding service to resolve addresses to coordinates and map that to a
property by distance.
