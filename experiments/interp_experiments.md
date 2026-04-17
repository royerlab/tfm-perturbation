# Interpreting Why Tabular Foundation Models Work for Perturbation Prediction

## Goal

This document proposes a set of experiments aimed at explaining why tabular foundation models (TFMs) such as `TabPFN` and `TabICL` perform so well on perturbation prediction tasks in this project.

The motivation comes from two sources:

1. Our manuscript shows that TFMs consistently match or outperform specialized perturbation models across pseudobulk, cell-level, genome-wide, and developmental composition benchmarks.
2. The paper *A Closer Look at TabPFN v2: Understanding Its Strengths and Extending Its Capabilities* argues that tabular foundation models are powerful because they:
   - infer feature relationships on the fly rather than relying on fixed feature semantics,
   - construct highly separable internal representations,
   - and can often succeed via test-time divide-and-conquer strategies in challenging regimes.

The experiments below are designed to test analogous hypotheses in the perturbation prediction setting.

---

## Main mechanistic questions

### Q1. Do TFMs succeed because they use the most relevant training perturbations as context?

If true, TFMs should perform much better when their in-context support set contains perturbations that are similar to the query perturbation in embedding space or biological function.

### Q2. Do TFMs succeed because PCA creates the right geometry for in-context inference?

If true, performance should depend not only on dimensionality reduction, but on specific geometric properties such as orthogonality, variance concentration, and decorrelation.

### Q3. Do TFMs build a representation of perturbations that is more linearly separable than the raw input space?

If true, simple linear probes trained on TFM-derived embeddings should recover biologically meaningful structure and possibly approach end-task performance.

### Q4. Are perturbation responses simple in the leading components and harder only in lower-variance directions?

If true, linear models may already solve the dominant PCs, while TFMs provide an advantage on more difficult but still informative components.

### Q5. Are TFMs benefiting more from statistical geometry than from biological feature semantics?

If true, expression-derived geometric features should already suffice, while adding multimodal biological priors may provide little benefit or even hurt.

### Q6. Under what dataset conditions do TFMs help the most?

If true, TFM gains should correlate with measurable properties of the benchmark, such as the number of training perturbations, rank structure, effect sparsity, or query-support distance.

---to do 

## Proposed experiments

## 1. Context relevance / support-set ablation

### Motivation

The closest analogy to the TabPFN-v2 paper is that the model may be inferring feature and task structure from the examples it sees at test time. In our setting, this suggests that the choice of support perturbations may matter a lot.

### Hypothesis

TFMs perform well because they exploit a relevant local support set at inference time, effectively doing posterior-style prediction conditioned on similar perturbations.

### Experimental design

For each held-out perturbation, run `TabICL` and `TabPFN` under several support-set selection strategies with the same context size:

- full training set,
- random subset of training perturbations,
- nearest perturbations in perturbation embedding space,
- farthest perturbations in embedding space,
- pathway-matched perturbations,
- gene-family-matched perturbations,
- phenotype-neighbor perturbations based on observed train-train similarity.

Run this on the pseudobulk benchmarks first, where evaluation is already standardized.

### Readouts

- relMSE on top-20 DE genes,
- cosine similarity,
- phenocopy AUROC,
- recall@10,
- degradation curve as context quality decreases.

### Interpretation

- If nearest or biology-matched support sets nearly match full-context performance, this would suggest TFMs are using relevant local examples rather than just relying on their pretrained prior.
- If farthest or random supports degrade strongly, this supports the idea that context quality matters mechanistically.
- If performance is insensitive to support composition, then the main explanation may lie more in the pretrained prior and PCA geometry than in support-set retrieval.

### Suggested figure

A multi-panel plot showing performance versus support-set type and support-set size.

---

## 2. PCA geometry control experiments

### Motivation

The manuscript already shows that PCA is critical, and that replacing PCA with ICA or NMF causes large degradation. But this does not yet isolate which property of PCA matters.

### Hypothesis

TFMs benefit from specific geometric properties of PCA space, not just from dimensionality reduction alone.

### Experimental design

Starting from the current PCA pipeline, compare the following target-space transformations while keeping dimensionality fixed:

- standard PCA,
- PCA + whitening,
- PCA + random orthogonal rotation,
- PCA with equalized component variance,
- PCA with shuffled component order,
- random Gaussian projection to the same dimension,
- truncated PCA using only the top components,
- PCA using matched-dimensional tail components.

Perform the same analysis for input features where relevant.

### Readouts

- relMSE,
- cosine similarity,
- stability across folds,
- performance as a function of output dimension and transformation type.

### Interpretation

- If random orthogonal rotation preserves performance, then the important factor is likely low-rank decorrelated structure rather than axis semantics.
- If whitening hurts, then variance concentration in the leading PCs may be important.
- If random projections underperform PCA, then low rank alone is not sufficient.
- If tail PCs perform poorly even at matched dimension, then leading biological signal concentration is a key ingredient.

### Suggested figure

Barplot or lineplot comparing perturbation-prediction performance across matched-dimension latent spaces.

---

## 3. TFM representation probing and linear separability

### Motivation

The TabPFN-v2 paper argues that the model builds highly separable representations. We should test whether something analogous happens for perturbation prediction.

### Hypothesis

TFMs transform perturbation examples into an embedding space where biologically meaningful structure is more linearly separable than in the raw feature space.

### Experimental design

Extract intermediate or final TFM representations for perturbations and compare them to:

- raw perturbation embeddings,
- PCA input features,
- CatBoost leaf embeddings or predictions,
- specialized model embeddings where available.

Train simple linear probes on these representations to predict:

- perturbation family,
- pathway membership,
- top phenocopy neighbors,
- direction of major DE program,
- whether a perturbation belongs to a hard or easy fold,
- cell-type transfer success in the cell-level benchmark.

For regression-style tasks, also train linear models on TFM representations to predict the target pseudobulk PCs and compare with the full TFM.

### Readouts

- linear probe accuracy or AUROC,
- neighbor recovery,
- probe performance relative to full TFM,
- 2D visualization of embeddings via PCA or UMAP.

### Interpretation

- If linear probes on TFM embeddings approach full-model performance, this would support the claim that TFMs construct a representation where the task is nearly linear.
- If raw inputs remain poorly separable while TFM embeddings separate clearly, this is strong mechanistic evidence.
- If no substantial separability gain appears, then TFM gains may come more from in-context prediction than from representational remapping.

### Suggested figure

Three panels:

- raw input embedding visualization,
- TFM embedding visualization,
- linear-probe performance summary.

### Practical note

This experiment is especially attractive if internal representations can be extracted consistently for both `TabPFN` and `TabICL`. If only one exposes convenient internals, the experiment can still be useful as a case study.

---

## 4. Per-PC difficulty decomposition

### Motivation

The manuscript currently hypothesizes that perturbation effects are approximately linear in PCA space. This should be tested directly rather than stated only conceptually.

### Hypothesis

The leading PCs are easy and perhaps nearly linear, while lower-variance but biologically relevant PCs are harder and are where TFMs provide most of their advantage.

### Experimental design

For each target PC separately, compare predictors such as:

- mean baseline,
- ridge regression,
- elastic net,
- kernel ridge,
- CatBoost,
- `TabPFN`,
- `TabICL`.

Then relate per-PC performance to properties of the component:

- explained variance,
- loading sparsity,
- enrichment for DE genes,
- association with known perturbation programs,
- stability across folds.

### Readouts

- per-PC `R^2`,
- per-PC rank ordering of models,
- cumulative performance as more PCs are included,
- correlation between PC explainability and model gain.

### Interpretation

- If linear models already solve top PCs but TFMs help more on intermediate or lower PCs, then the TFM advantage is more nuanced than "everything is linear."
- If TFMs mainly help on noisy tail PCs with no clear biological enrichment, then gains may be less biologically meaningful.
- If TFMs improve specifically on lower-variance but biologically enriched PCs, that is a very strong result.

### Suggested figure

A lineplot of per-PC performance versus PC index, with model curves overlaid.

---

## 5. Geometry versus biological semantics

### Motivation

The manuscript already shows that multimodal features often do not help. This can be sharpened into a direct test of whether TFMs rely more on statistical geometry than on curated biological semantics.

### Hypothesis

TFMs derive most of their strength from the geometry of the expression-derived tabular problem rather than from domain-specific semantic embeddings.

### Experimental design

Compare the following feature regimes:

- expression-derived geometry only,
- multimodal biological priors only,
- geometry + multimodal priors,
- geometry + shuffled/noisy nuisance modalities,
- geometry + random synthetic modalities matched in dimension.

Possible geometry-only features include PCA-based expression summaries, perturbation effect embeddings derived from control/observed structure, and simple expression statistics.

### Readouts

- relMSE,
- cosine similarity,
- robustness to nuisance features,
- sensitivity to feature dropout,
- calibration of model performance under added irrelevant modalities.

### Interpretation

- If geometry-only features remain strongest, that supports the "structure over semantics" story.
- If nuisance modalities hurt substantially, that suggests TFMs are not automatically immune to irrelevant inputs.
- If well-chosen biological priors help only in certain datasets, that would refine the manuscript's current broader claim.

### Suggested figure

Grouped bars comparing performance under feature regimes, plus a robustness plot under nuisance feature injection.

---

## 6. Meta-analysis of when TFMs help most

### Motivation

The TabPFN-v2 paper performs a meta-feature analysis across tabular datasets. We can do the biological analogue across folds and datasets in this benchmark suite.

### Hypothesis

TFMs are strongest under a specific set of data conditions rather than uniformly across all regimes.

### Experimental design

For each dataset and fold, compute the gain of `TabPFN` or `TabICL` over `CatBoost`, `PRESAGE`, or the best specialized baseline. Then regress or classify this gain using dataset/fold descriptors such as:

- number of training perturbations,
- number of cells per perturbation,
- average perturbation effect size,
- distance from test perturbations to nearest training perturbation,
- low-rank structure of the target,
- DE sparsity,
- cell-state heterogeneity,
- control-to-perturbed variance ratio,
- modality redundancy.

Fit a simple interpretable model, such as a shallow decision tree or sparse linear model.

### Readouts

- predictive performance of the meta-model,
- feature importance,
- simple decision rules that distinguish "TFM-favorable" from "TFM-unfavorable" settings.

### Interpretation

This would let us replace a generic conclusion with a sharper one, for example:

- TFMs help most when training perturbations are limited,
- TFMs help most when the response is low-rank and sparse,
- TFMs help most when held-out perturbations are moderately close to the training manifold,
- TFMs help less when the target is dominated by near-zero effects or when scale becomes too large.

### Suggested figure

A shallow decision tree or coefficient plot summarizing the main determinants of TFM advantage.

---

## 7. Divide-and-conquer scaling experiments

### Motivation

The external TabPFN-v2 paper also argues that some of the model's limitations can be mitigated with post-hoc divide-and-conquer. Our manuscript includes large-scale settings such as CD4 genome-wide perturbation prediction, making this especially relevant.

### Hypothesis

Some TFM limitations in the largest perturbation benchmarks are not fundamental and can be reduced through smarter test-time decomposition.

### Experimental design

Evaluate variants such as:

- support-set subsampling by nearest perturbations,
- bagging over support subsets,
- prediction by perturbation clusters,
- feature-subspace bagging,
- donor-specific or cell-state-specific partitioning,
- retrieval-then-inference pipelines.

This is especially relevant for `cd4_gw`, where the number of perturbations is large and many effects are weak.

### Readouts

- performance versus inference cost,
- variance across folds,
- comparison to vanilla TFM and CatBoost,
- whether gains are concentrated in large-scale settings.

### Interpretation

- If divide-and-conquer methods help only on CD4 GW, then scaling rather than modeling may be the bottleneck.
- If no gains appear, then current TFM performance may already saturate what the current features allow.

### Suggested figure

Performance versus computational budget for vanilla and divide-and-conquer TFM inference.

---

## Recommended priority order

If we only pursue a small number of additions for the paper, the highest-priority experiments are:

1. `Context relevance / support-set ablation`
2. `PCA geometry control experiments`
3. `TFM representation probing and linear separability`

These three experiments most directly address the mechanistic question of why TFMs are strong in this setting and would form a coherent new subsection in the manuscript.

---

## Minimal high-impact package

If we want one compact new figure and one subsection, the following combination is likely best:

- Panel A: context relevance ablation,
- Panel B: PCA geometry controls,
- Panel C: linear probe on TFM representations.

A suitable subsection title would be:

**Why do tabular foundation models work for perturbation prediction?**

This would strengthen the current discussion by replacing broad hypotheses with direct evidence.

---

## Expected manuscript-level claims if results are supportive

If the experiments above work as expected, they would support a much sharper interpretation of the manuscript's results:

- TFMs succeed not because they contain biological prior knowledge, but because they can perform strong posterior-style inference over well-structured tabular contexts.
- PCA is not just a compression trick; it creates a latent geometry that makes perturbation prediction amenable to in-context inference.
- TFMs construct a representation in which biologically relevant perturbation structure becomes more separable and easier to predict with simple downstream rules.
- The strongest gains arise in low-data, low-rank, moderately extrapolative regimes rather than uniformly across all perturbation settings.

---

## Caveats

- Internal-attention analysis may be easier for `TabPFN` than for `TabICL`, depending on what model internals are exposed.
- For that reason, behavioral experiments and representation probes are likely more robust than purely internal interpretability analyses.
- Some experiments may be easiest to prototype first on the five pseudobulk datasets before extending to CD4 GW or zscape.

---

## Concrete next step

The most efficient next step would be to implement the three highest-priority experiments on the pseudobulk benchmarks first:

1. support-set relevance ablation,
2. PCA geometry controls,
3. representation probing with linear probes.

These are likely sufficient to produce one strong mechanism figure for the paper.
