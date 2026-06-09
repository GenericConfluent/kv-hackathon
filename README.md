# Setup
```bash
wget https://download.pytorch.org/libtorch/cu129/libtorch-shared-with-deps-2.11.0%2Bcu129.zip
```

# Initial Thoughts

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
 

