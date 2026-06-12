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

The project does NOT:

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

The project DOES:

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
We use the city of #link("https://opendataedmonton.ca/")[Edmonton open data] specifically the following:
- Property assessment data
- Crime data
- Building permits
- Park data

= Architecture
We can bake in the comparable estimation logic since its structure is already clear. For some query property $q$ and a set of comparable properties $cal(P)$, we can estimate the target price as follows:
$
  v(q) = sum_(p in cal(P)) v(p) dot v(q) / v(p) dot "sim"(p, q)
  approx sum_(p in cal(P)) v(p) dot exp(g(q) - g(p)) dot "sim"(p, q)
$

where $sum_(p in cal(P)) "sim"(p, q) = 1$.

Predicting price directly is a bad idea for three main reasons:
1. The whole point of comparables is to end up with a justification for a valuation (I think?)
2. Price level.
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

(EDITOR: I don't know if this is the best way to explain this)

The last thing we can do to make the target easier is to bake in our assumptions
of the form of the function. The above implies that the relative value needs to
be additive ($f(A, C) = f(A, B) + f(B, C)$ we want consistency between our
relative valuations), and its easier to just have that be an inductive bias than
a learned property. Note that additivity also guarantees antisymmetry ($f(A, B)
= -f(B, A)$) which is another property we would expect.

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

(EDITOR: Wait help, we have two tasks here, scoring and relative price prediction. How do we explain their relation)
