# GPT-5.5 Methodological Review

This review focuses on methodology, hypotheses, experimental design, evaluation, comparator fairness, and reproducibility. It intentionally does not address typos, wording, citation polish, or formatting.

## Overall Assessment

The paper makes a strong and interesting empirical case that frozen tabular foundation models, when paired with PCA decomposition and careful perturbation featurization, are competitive perturbation prediction baselines across several biological scales. The strongest results are the pseudobulk Perturb-seq benchmarks and the zscape strict timepoint-holdout task, where TabPFN is now correctly reported as the strongest aggregate model.

The main scientific risk is not that the tabular models are weak. The risk is that the manuscript sometimes turns a strong pipeline result into a broader claim about biological inductive biases being unnecessary. Several comparisons mix differences in model architecture, preprocessing, feature engineering, target decomposition, pretraining scale, and evaluation metrics. A skeptical reviewer can therefore argue that the experiments show "TFMs plus strong preprocessing and feature design are competitive," but do not cleanly isolate why.

## Highest Priority Concerns

### 1. Full-cohort HVG selection in OpenProblems is a leakage risk

The OpenProblems gene panel is selected using `scanpy.pp.highly_variable_genes` on the raw counts of the full cohort before cross-cell-type prediction. For a T-cell to NK/B/Myeloid prediction task, this means the evaluation gene set is influenced by held-out target cell types and conditions.

This may be benchmark-standard, but methodologically it is still a leakage or transductive preprocessing concern. A reviewer could ask whether the TFM advantage persists when HVGs are selected from source/training cells only, or from controls only.

Recommended response:

- Add a sensitivity analysis with source-only or training-only HVGs.
- If that is not feasible, explicitly state that this follows the benchmark protocol and scope the claim accordingly.

### 2. The TFM-vs-STACK cell-level comparison is a pipeline comparison, not a clean inductive-bias comparison

The tabular models use log-normalized expression, PCA, optimal-transport matching on controls, and per-donor fitted regressors from source-control to target-control cells. STACK uses raw counts, its fixed 15k gene vocabulary, zero-shot generation, and is later log-normalized/intersected for evaluation.

Even if evaluation is aligned on the same gene panel, the methods do not differ only in "biological vs tabular inductive bias." They also differ in preprocessing, supervision, output space, and task-specific alignment.

Recommended response:

- Frame the result as a comparison of full pipelines.
- Avoid implying that this alone refutes the value of single-cell biological pretraining.
- Add or discuss ablations isolating OT, PCA, and control-pair regression from the TFM itself.

### 3. Top-k DE metrics use oracle gene sets from the held-out response

Relative MSE and cosine are computed on the top-k differentially expressed genes of the true held-out perturbation. This evaluates accuracy on genes already known, from the test response, to be important.

This is a valid diagnostic metric, but it does not measure end-to-end discovery of which genes change. It also makes the bootstrap oracle extremely strong and complicates comparison to work using fixed gene panels or all-gene metrics.

Recommended response:

- State clearly that top-k DE metrics are oracle-gene-set metrics.
- Add fixed-gene, all-gene, or predicted-DE-set metrics if possible.
- Interpret bootstrap gaps as metric-dependent, not as a universal achievable ceiling.

### 4. Protocol details are still inconsistent across short methods and appendix

Several benchmark specifications appear stale or contradictory:

- Cell-level PCA is described as `d=100` in the short methods, but the appendix cell-match pipeline uses `k=50`.
- The cell-level benchmark is described as 5k HVGs in places, while the headline OpenProblems table uses 2k HVGs.
- CD4 is described as top-5k HVGs in the short methods, while the appendix uses the union of top-3,000 HVGs and on-target genes, yielding about 8.9k genes per donor.

These are not conceptual flaws, but they are reproducibility problems and easy reviewer targets.

Recommended response:

- Add a compact protocol table listing, for each benchmark, the exact gene panel, PCA dimensions, split, features, target, and metrics.
- Remove stale values from the prose.

### 5. Broad claims about "consistent" superiority are too strong

The pseudobulk benchmarks support strong TFM performance. However, the CD4 genome-wide task is modest in absolute terms and often close to the Mean baseline. The CD4 DESeq2-target variant in the appendix also shows learned models collapsing near the Mean baseline on relative MSE.

The zscape section now supports TabPFN as the strongest aggregate model, but it tests strict developmental timepoint extrapolation, not all forms of organism-scale or novel-intervention generalization.

Recommended response:

- Replace "consistently outperform every specialized baseline" with benchmark-specific language.
- Distinguish "best aggregate model on this metric" from "clearly solves the biological prediction problem."

## Medium-Priority Methodological Concerns

### 6. "No biology-specific pretraining" is not equivalent to "biology-free" or "weak-prior"

TabPFN and TabICL bring substantial synthetic pretraining priors. In several settings, they also rely on strong biological feature construction: perturbation expression embeddings, external reference datasets, protein/text/structure embeddings, STRING, DepMap, and training-fold co-expression PCA.

This matters because the hypothesis is framed partly as a challenge to biology-specific architectures. The evidence supports a more precise claim: a frozen tabular prior plus strong featurization can be highly competitive.

Recommended response:

- Separate three components: tabular foundation pretraining, biological feature construction, and PCA target decomposition.
- Include ablations with expression-only, external-prior-only, and minimal-feature inputs.

### 7. Statistical support for model rankings is limited

Most comparisons are reported as mean plus standard deviation or SEM over a small number of folds or donor/cell-type aggregates. Some gaps are small relative to fold variability. The paper does not report paired statistical tests, confidence intervals for paired differences, or hierarchical uncertainty models.

Recommended response:

- Report paired fold-level deltas for the main claims.
- Add bootstrap confidence intervals or paired tests where fold pairing is meaningful.
- Avoid strong ranking language when intervals overlap substantially.

### 8. zscape tests stage extrapolation, not novel perturbation extrapolation

The strict timepoint holdout is a valuable and difficult split: the held-out developmental stage is absent from training. However, validation perturbations can appear at other timepoints in training. Thus the split primarily tests developmental-stage extrapolation under known perturbation identities, not prediction for entirely unseen interventions.

Recommended response:

- Keep the strict timepoint-holdout result, but describe it precisely.
- Add perturbation-holdout and timepoint-plus-perturbation-holdout variants if claiming broader organism-scale generalization.

### 9. zscape targets are compositional but modeled with Euclidean PCA

The target is a vector of cell-type proportions. The tabular models predict in PCA space and invert back to the 98-dimensional vector. These predictions are not guaranteed to be nonnegative or sum to one. Rare cell-type/timepoint pairs are dropped, and absent slots are filled with zero.

This may work empirically, but it is not a simplex-aware model. Pearson, Spearman, and R2 over raw proportions can hide calibration or compositional validity problems.

Recommended response:

- Report whether predictions violate nonnegativity or sum-to-one constraints.
- Compare to a log-ratio or other compositional target parameterization.
- Consider renormalizing predictions and reporting whether rankings change.

### 10. FPS support-set selection uses response geometry

The support-set ablation uses farthest-point sampling over training pseudobulk effect vectors. This is a stronger policy than random subsampling because it uses response geometry. That is a reasonable scientific experiment, but it should not be interpreted as an information-equivalent sampling baseline.

Recommended response:

- Emphasize that FPS assumes access to training response vectors.
- Run multiple random seeds rather than a single random draw.
- Show uncertainty for the 100% full-context baseline, not only for random/FPS subsets.

### 11. Some raw evidence files document missing or partial runs

The raw-results README notes missing or partial coverage for some artifacts, including pseudobulk rows, pct-train rows, CD4 coverage, and missing raw CD4 DE-stats data. The CD4 DESeq2-target table has PRESAGE completed for only 2/5 folds.

Recommended response:

- Resolve missing folds before submission where possible.
- If not possible, clearly mark affected comparisons as incomplete and avoid using them for headline claims.

### 12. CD4 tabular models use rich external biological features

The CD4 tabular models concatenate multiple perturbation feature sources, including five Perturb-seq references, protein/text/structure embeddings, STRING, DepMap, and a training-fold co-expression embedding.

This does not invalidate the benchmark, but it weakens a simple "domain-agnostic model beats biological models" interpretation. The model class is domain-agnostic, but the feature pipeline is not.

Recommended response:

- Add feature ablations for CD4.
- Distinguish biology-free model weights from biology-informed input features.

### 13. Mechanism analyses support a narrower conclusion

The support-set, geometry, and probing analyses are useful, but they point to a narrower mechanism than "TFMs learn reusable biological representations." The linear-probe study does not show a robust hidden-representation advantage over input features. The geometry ablation suggests that target-space subspace choice matters, and NMF improves cosine while not cleanly tracking relative MSE.

Recommended response:

- Frame the mechanism as in-context inference over a strong feature/target representation.
- Avoid implying that TabPFN hidden states encode superior reusable biological structure unless supported by additional evidence.

### 14. Phenocopy AUROC threshold construction is under-specified

The phenocopy AUROC definition uses a threshold based on pairwise cosine similarities. The text should explicitly state whether this threshold and the ground-truth neighbor graph are computed using training-only perturbations or whether held-out perturbations enter the pairwise distribution.

Recommended response:

- Specify train/test separation in the metric definition.
- If held-out perturbations influence the threshold, recompute using train-only thresholds.

### 15. Componentwise TFM regression ignores output covariance

TabPFN and TabICL fit one scalar model per PCA component. PCA makes this workable, but the model does not directly learn residual covariance or structured multi-output dependencies. This is especially relevant for gene programs and cell-type composition vectors.

Recommended response:

- Add residual covariance diagnostics.
- Compare to a multi-output model under the same PCA and features.

## zscape-Specific Note After Text Update

The earlier concern about stale zscape numbers has been addressed in the manuscript text. The table values are now treated as the source of truth:

- TabPFN: Spearman 0.808, R2 0.704
- CatBoost: Spearman 0.763, R2 0.662
- TabICL: Spearman 0.741, R2 0.604
- Prophet: Spearman 0.533, R2 0.651

With this update, zscape supports the claim that TabPFN is the strongest aggregate model. The remaining zscape caveats are about scope: strict timepoint extrapolation is not the same as novel-perturbation extrapolation, and cell-type proportions are compositional targets.

## Recommended Revision Strategy

1. Fix remaining protocol inconsistencies before submission, especially gene panels, PCA dimensions, and benchmark-specific preprocessing.
2. Re-scope the central thesis from "biology-specific priors are unnecessary" to "frozen tabular regressors plus strong preprocessing and featurization are competitive perturbation-prediction baselines."
3. Add a small set of decisive controls: training-only HVGs, fixed-gene/all-gene metrics, TFM feature ablations, paired statistical tests, and a zscape perturbation-holdout supplement.
4. Make the main claims metric-specific and benchmark-specific. This will make the paper harder to attack while preserving the strongest empirical message.
