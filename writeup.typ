#set page(margin: 2.4cm, numbering: "1")
#set text(font: "New Computer Modern", size: 10.5pt)
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.")
#show heading.where(level: 1): set block(above: 1.4em, below: 0.8em)

#align(center)[
  #text(17pt, weight: "bold")[Residential Property Valuation & Comparables]
  #v(0.3em)
  #text(10.5pt)[A Siamese log-ratio pipeline in Rust (`tch-rs`, `polars`, `plotters`)]
]

#v(1em)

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
publically available transactions are against TOS to scrape.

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

Thats it. I ignored everything else to focus on the core of the problem and get
it to as high of a standard as possible within my 12-hour timeline. I
deliberately restrict comparable finding to within a single city. This sidesteps
two problems at once:

1. *Data sparsity*: The model surface is only densely sampled where properties actually exist, and stretching it across cities would force the encoder to interpolate over regions it has never seen. Additionally, I wanted to primarily do a context based valuation. Getting a sufficient amount of reasonably accurate detailed data is troublesome enough for one city, adding more cities means using requires the intersection of data fields across cities (tossing alot of useful info) or dealing with missing data.

2. *Out-of-bounds context*: cross-city valuation drags in factors that have no analogue inside a single market &emdash; distance to the ocean, commute and travel geography, regional cost-of-living and labour effects. By staying intra-city these confounders are held effectively constant and drop out of the comparison entirely, so the model can spend its capacity on the structural and locational signal that actually distinguishes nearby homes.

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

This the above problem is actually a broadening of the standard ranked retrieval problem faced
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
We can bake in the comparable estimation logic since its structure is already clear. For some query property $q$ and a set of comparable properties $cal(P)$, we can estimate the target price as follows:
$
  v(q) = sum_(p in cal(P)) v(p) dot v(q) / v(p) dot "sim"(p, q)
  approx sum_(p in cal(P)) v(p) dot exp(g(q) - g(p)) dot "sim"(p, q)
$

where $sum_(p in cal(P)) "sim"(p, q) = 1$.

Then all we need is a way to estimate $v(q) / v(p)$ and some space in which to
perform the similarity comparison. We also need a space in which to compare the
property features and to do that I will use the vector $phi$ which is the last
hidden layer of the property encoder. We can then apply the property encoder to
the query property $q$ and the comparable properties $p$ to get their encoded
representations and use some similarity metric to compare them.

Above you can see the estimator $g$ that is learned
to estimate the price ratio, there is a bit of thought that went behind it so I'll walk
through the primary network target now.

== The Primary Network Target
Predicting price directly is a bad idea for three main reasons:
1. The whole point of comparables is to end up with a justification for a valuation (I think?)
2. Price level changes over time, though "intrinsic value" does not.
3. Heteroscedasticity of price (the variance increases as price increases which leads to a heavier weighting on the loss of high valued properties).

The other problem on our hands is that the single scalar price is not a very
good way to compare teh similarity of properties. What scoring function should
we use? And what properties would make it nice? The natural feature to use in
this context *is* "value." But what we mean by similar in the context of
comparable finding is "of equivalent value in the same sense" since we are
trying to estimate the value of a property given the values of others (partly so
that the other properties may be used as evidence of the value target property).
That "same sense" is why we need ML: the \$500k downtown condo and \$500k
bungalo in the suburbs have the same value, but they don't serve as sufficient
evidence for the value of eachother.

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
the same" since we quantify what the discreptancy is worth.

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
surprisingly high rank (13-26 dimensions depending on wether you go of the SVD
or use entropy to compute the rank.)

That alone is not enough, we also want a decorrelated representation of
meaningful features. I asked Claude about some options to try to force a better
representation and it introduced me to VICReg (basically adding a regularization
term for variance, invariance, and covariance to ensure the dimensions are
decorrelated). The invariance constraint (temporal consistency) ended up being
useful for informing the model that between years the same property should have
a similar representation (properties ought to be their own comparables across
years maybe, hopefully). But it of course cause the collapse of alot of the
representation. The other constraints ended up hurting model performance so they
were abandoned (they did make the representation basically full-rank but not
full of information that would be useful to a comparison).

In order to encourage richer representation heads were added to the model to
predict price trend and volatility and they helped cancel the effects of
the invariance constraint.

== Uncertainty Estimation
To estimate uncertainty I just trained an ensemble to get a set of predictions
per target. This does linearly increase inference time but uncertainty
information is important for understanding the risk, it is a very useful metric
for allocating furthur reasoning resources in a full agentic system which is
iteratively pulling data and making much more involved choices.

= Limitations and Extensions

*Poor Value Estimation.* The model estimates property values not by sale prices
which are what we want to predict, but by tax-assessed value. Some fine tuning
on a dataset of actual sale prices would likely yield better value estimates.
Again since I was not able to procure any actual sale price data I was not able
to tune the model myself. But I did look at some actual sale data and the
predictions of the model and I found that the model consistently under-estimates
the property values (of all the predictions I ran only one ouput ended up over
estimating the value on a low valued property).

*Broaden Context.* The model could be extended to find comparables within
different cities by simply training on city specific data. But as it is it would
not be able to find comparables between different cities because it has no
mechanism for quantifying the similarity/difference in the environment of
different cities.

*Mediocre Similarity Space.* The similarity space is not ideal, it does seem to
choose reasonable comparables but that is only because it seemingly likes to
rank similarity by similar in value and similar in location (this is an
observation I made anecdotally I have no statistics to back up this assertion).
Still that is what one would expect from a system that primarily relies on
context features rather than property features.

A richer space could perhaps be trained if there was a comparables dataset
available so a loss term could be added to ensure comparables are near together
and "anti-comparables" are far apart. An LLMs baked in biases could be leveraged
to assemble this in a cost efficientway.

*Data Limitation.* Ideally the model should be able to use the data that is
available for decision making, and there was some data I did not include in the
training set (schools, workplaces, etc). Flexible context analysis and missing
data imputation with scalar fields using Google Places API to extend inference
to additional cities and allow a variable sized information input to the model.

*Address Resolution.* Address resolution to account number is just done
basically by a DB lookup. A more user-friendly and sophisticated approach would be
to use a geocoding service to resolve addresses to coordinates and map that to a
property by distance.
