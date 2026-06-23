# Critical Methodological Review

**Paper:** "Prior-Fitted Networks Are Competitive Cellular Perturbation Predictors Across Biological Scales"
**Reviewer model:** Claude Opus 4.7 (1M context)

This is a reviewer-style critique focused on methodology, hypothesis-validity, and benchmark integrity. Numbered by severity within each section. Page/line references are to `paper/manuscript.pdf` (31pp) and `paper/sections/{methods,results,appendix,discussion}.tex`.

---

## 1. Statistical significance & effect sizes — **HIGH severity**

### 1.1 Headline rankings are within reported uncertainty
- **Table 1 (cell-level)**: TabPFN(OT) Pearson Δ 0.569±0.049 vs TabICL(OT) 0.563±0.022 vs CatBoost(OT) 0.552±0.022. The "best" annotation hides that the gaps (0.006–0.017) are inside the SEMs (0.022–0.049). Same on DE Spearman (0.682±0.087 vs 0.663±0.050).
- **Table 2 (CD4 GW)**: TabPFN's relMSE 0.848 vs CatBoost 0.856 (gap 0.008, SEM 0.013–0.016). TabPFN AUROC 0.532 vs CatBoost 0.533 — the "winner" depends on rounding.
- **Zebrafish (Fig 3)**: TabPFN 0.865, CatBoost 0.850, Prophet 0.836, TabICL 0.829, all within 0.04 Pearson with N=5 folds.

No formal pairwise testing (paired bootstrap, fold-paired Wilcoxon, sign tests) is reported. Given the small N and overlapping CIs, the qualitative ordering is not statistically supported.

### 1.2 Multiple comparisons
4 settings × 5+ datasets × 6 metrics × 7+ models ≫ 100 individual comparisons, with no multiple-testing correction. "TabPFN leads on Pearson Δ" / "TabICL leads on Recall@10" cherry-picking is unprincipled at this scale.

### 1.3 Tiny absolute effective N
- **Zebrafish**: 70–80 training rows per fold against a 98-d output (32 PCA components fit independently). At fold 4 (72hpf) the val set is 6 perturbations. SEMs from N=5 folds with this much per-fold variability are nearly meaningless.
- **CD4 GW**: only **2 donors**. The reported "std across 2 donors × 5 folds" conflates donor and fold variance. Donor effects are typically much larger; a leave-one-donor-out protocol would actually test the "primary T cell" generalization claim.

---

## 2. Benchmark informativeness — **HIGH severity**

### 2.1 The CD4 GW benchmark is at the edge of being non-informative
All learned models cluster within ~0.02 relMSE of the Mean baseline; AUROCs are 3–5 points above chance; cosines for most learned models are *negative*. The paper acknowledges "weak per-perturbation signal" (logFC σ ≈ 0.057) but still ranks models. If all learned models are at chance, ranking the "best of weak" is dubious. The DE-stats target variant in Appendix H.1 makes this worse: when targets are switched to the more standard DESeq2 logFC, *every* learned model collapses to ≤0.011 from the Mean baseline on relMSE, and the cosine ordering completely flips (scGPT now leads at +0.150). Robustness across plausible target parameterizations is therefore *poor* and inconsistent — but this caveat is in the appendix, not the headline result.

### 2.2 The 43–59× Bootstrap–to–best-model gap
Table 4: Bootstrap relMSE 0.007–0.017 vs best learned 0.377–0.729. The paper defends the gap by calling Bootstrap an "oracle" because it sees held-out cells. **But Cole et al. 2026 (cited)** *closed* this gap on the same Essential datasets with fusion models. The paper attributes the discrepancy to "metric choice (top-k DE)" but never shows the comparable head-to-head: e.g., TabPFN on the same all-gene L2 metric Cole et al. used. Without that, the conclusion "TFMs are competitive" only holds in a metric regime where the *ceiling* is also reachable by other methods that the paper claims to have surpassed.

### 2.3 Absolute performance is modest in absolute terms
relMSE around 0.4–0.7 on top-20 DE genes means models capture roughly half the squared variance on the *easy* (high-effect) genes. Cosines of 0.4–0.6 mean predictions are weakly aligned with truth. Reporting differences of 0.01–0.05 between models in this regime as meaningful, while the absolute ceiling is so far from 1.0, may be over-interpreting noise.

---

## 3. Methodological framing vs. actual pipeline — **HIGH severity**

### 3.1 The "in-context Bayesian inference" framing is not what the pipeline does
Eq. 2 sets up TFMs as approximate Bayesian posterior-predictive inference — but the **actual pipeline runs 128 independent univariate regressions** per perturbation, one per PCA component. This:
- Discards cross-component dependencies. PCA components are linearly orthogonal but not statistically independent in *response* to perturbation; a multi-output joint posterior over (z₁, …, z₁₂₈) is *not* what the pipeline computes.
- Reduces "amortized inference over perturbation prior" to "use a pretrained tabular regressor 128 times."
- Creates an asymmetric comparison vs. multi-output specialized models (PRESAGE, scGPT, STACK), which are penalized for trying to model joint output structure that the TFM pipeline simply factors out.

The paper does not test the per-component independence assumption. CatBoost(MultiRMSE) — the only joint baseline — often *underperforms* per-component TabICL/TabPFN. This deserves explicit analysis: is joint output modeling actually hurting CatBoost (suggesting the cross-component info is small) or is CatBoost just mistuned?

### 3.2 PFN ≠ TabICL conflation
TabPFN (Hollmann et al. 2025) is a Prior-Fitted Network that performs approximate Bayesian posterior-predictive inference. TabICL/TabICLv2 (Qu et al. 2026) is a tabular ICL transformer with a *different* training procedure (synthetic data, but not the PFN Bayesian framework in the same way). The paper's title and Section 3.1 frame the entire claim around "Prior-Fitted Networks" / Eq. 2, but most experiments use TabICL. The Bayesian posterior-predictive framing is technically correct only for TabPFN.

### 3.3 "Featurization matters more than architecture" — but the featurization is itself the object of the inductive bias
The paper concludes "featurization matters more than architecture-specific biological inductive biases" (Discussion §5). But the featurization (gene co-expression PCA on training logFC, gene-target embeddings, optional ESM/BioGPT/StringDB) **encodes substantial biological structure**. The relevant null hypothesis is not "TFM + biological-feature-engineering vs specialized architecture" but "TFM + biological feature engineering vs specialized architecture + biological feature engineering". The paper is comparing two pipelines that share most of the biological inductive bias and concluding that specialized *architecture* doesn't add value — that is a narrower claim than what the abstract suggests.

---

## 4. Confounds and potential leakage — **HIGH–MEDIUM severity**

### 4.1 Cell-level: PCA basis includes target-cell-type controls
Appendix A.5: "For each target cell type c, fit `sklearn.decomposition.PCA` with k=50 components on the row-stacked matrix [S^ctrl; T_c^ctrl]." The PCA basis encodes the target cell type's variation structure. Even though target *labels* (drug-treated targets) are held out, the *subspace* that the regressor is trained and tested in is shaped by the target distribution. This is a subtle conditioning effect that may inflate cross-cell-type results. The honest comparison would refit PCA on source controls only and project target controls into that space.

### 4.2 Co-expression embedding leakage scope is ambiguous
The default perturbation feature is "PCA over the training-fold logFC matrix" (Methods §3.3, line 153–157). Each row of this matrix is a perturbation, columns are genes; the gene embedding is `E_g(p)` — a column factor. Whether the held-out perturbation's row is excluded from the PCA *fit* before extracting the column embeddings is not stated. If the test perturbation's effects participate in the SVD, its target-gene embedding contains information about its own response. This is a single-line clarification that has large implications and should be made explicit.

### 4.3 OT matching is doing substantial work that STACK does not get
The cell-level pipeline embeds two strong inductive biases that STACK does not receive:
1. Shared PCA on source+target controls (linear cell-state structure).
2. OT-based pairing in PCA space (transport regularity assumption).

Comparing TabICL(OT) to STACK is comparing "TabICL + OT pipeline + shared PCA" against "STACK alone." The Appendix Table 5 (NN ablation) shows OT contributes +0.07–0.11 Pearson Δ over NN matching — this is most of the gap to STACK. A fair comparison would either (i) feed STACK the OT-matched pairs, or (ii) provide a "TabICL + NN" comparison that is reported alongside STACK in the headline table. As presented, the "STACK loses to TabICL" claim is largely a "OT pipeline beats STACK pipeline" claim.

### 4.4 Diversity-aware FPS *beats* full context — quietly damaging finding
Appendix G.1: with **25% of training perturbations** (FPS-selected), TFMs *exceed* the 100% baseline on RPE1 Essential (TabPFN +0.041 cosine) and match it on Jurkat. This is presented as a positive feature ("diversity-aware curation"), but it actually means:
- The model gets *worse* with more data when that data is redundant.
- True foundation models should benefit from more in-context examples; PFNs apparently do not robustly.
- It undermines the "data efficiency" framing. "Data efficient" should mean "competitive with less" — here it instead means "best at less."
- This is consistent with attention-mechanism brittleness (long-context degradation), not with strong amortized inference.

This deserves to be a primary finding, not a buried appendix observation.

---

## 5. Baseline fairness — **MEDIUM–HIGH severity**

### 5.1 Specialized baselines are not hyperparameter-searched
Appendix B fixes a single hyperparameter setting per baseline:
- **PRESAGE**: bs=16 (256 for k562_gw), lr=2.4e-3, epochs=10000. No search.
- **scGPT**: 20 fine-tune epochs, lr=1e-4. No search.
- **scLAMBDA**: 200 epochs, latent_dim=30. No search.
- **TFMs**: PCA dimensions tuned (Figure 9 sweep), n_estimators chosen, ignore_pretraining_limits=True.

The conclusion "biological pretraining doesn't help" depends on these baselines being well-tuned per-dataset. Without tuning, the comparison runs at unknown disadvantage. Even a small-grid search per baseline (e.g., 3×3 grid on lr × epochs) would strengthen the claim substantially.

### 5.2 Missing baselines that would close down the explanation space
- **k-Nearest-Neighbor in feature space** for pseudobulk: predict test perturbation as kNN-weighted mean of training-perturbation effects. This is the simplest "use the support set" baseline. If TFMs only marginally outperform kNN, the in-context inference advantage is mostly retrieval.
- **Target-gene-only ridge regression** mapping the target gene's PCA-co-expression embedding to the response. Tests whether the multi-feature pipeline adds anything over a one-modality regression.
- **CatBoost per-component** (not MultiRMSE). The current CatBoost is joint; per-component CatBoost would isolate "in-context inference" from "per-component decomposition."

### 5.3 Prophet trained from scratch is a weak comparator
The zebrafish baseline (Prophet) is a 646K-param Transformer trained **from scratch** on 70–80 rows/fold. Beating this with a *pretrained* TFM is unsurprising and isn't really a foundation-model vs specialist comparison — it's pretrained vs scratch. A stronger zebrafish comparator would be Prophet pretrained on related compositional data, or even Prophet given the same pretrained PFN backbone.

---

## 6. Overstated claims — **MEDIUM severity**

### 6.1 "Across biological scales" oversells the diversity
The "scales" are TARGET TYPES (cell, pseudobulk, composition) and partly DATASETS. They are not independent biological scales:
- Cell-level: 1 benchmark (OpenProblems chemical), all cell lines.
- Pseudobulk: 5 datasets, all from 2 papers (Nadig + Replogle), all immortalized cell lines.
- CD4: 1 study, 2 donors.
- Zebrafish: 1 study (zscape).

Pseudobulk is mathematically just averaging cells from cell-level. Tissue-level, organism-cross-species, in-vivo, primary-vs-immortalized comparisons are absent. Paper would benefit from saying "across four prediction settings" rather than "biological scales."

### 6.2 The multi-modal negative result is buried
The repository is named `tfm_perturbation`. The paper's framing in §1 motivates evaluating multi-modal representations. Yet the headline finding is that multi-modal features (ESM, BioGPT, CellProfiler, StringDB, etc.) **degrade performance by ~17%** on top-20 DE relMSE (line 228–232) and the leave-one-out (Fig 10) shows |Δ|<1% per modality — i.e., no modality is doing real work. This is buried and downplayed. Two implications the paper should engage with:
1. If multi-modal isn't helping, the headline question of the *project* is essentially negative.
2. Concatenation + PCA may be the wrong fusion strategy. Without testing alternatives (per-modality attention, MoE, modality-specific calibration), "modalities introduce noise" is overstated; the more accurate statement is "naive concatenation of high-dim modalities under the current PCA pipeline is dominated by within-modality variance."

### 6.3 "Top-variance subspace is what matters" — contradicted by the NMF result
Appendix G.2 (Fig 8): NMF (a non-orthogonal, non-variance-maximizing decomposition) **improves over PCA by +0.117 cosine on average** (TabPFN HepG2 +0.20). The paper notes this is "an open follow-up" but it materially undermines the geometric story: a basis that does *not* preserve top variance and is *not* orthogonal beats PCA. So the load-bearing property is *not* "top-variance subspace." The honest interpretation is that the geometric story is incomplete; "PCA is sufficient" is true but "top-variance subspace is necessary/uniquely good" is contradicted by the paper's own data. This deserves to be in the main text or fully resolved before publication.

### 6.4 Linear-probe study (G.3) is presented as supporting the in-context-inference mechanism, but the evidence is weak
- Restricted to TabPFN only (TabICL has no embeddings API).
- Capacity confound (640-d x_pca vs 192-d hidden_emb).
- P1 (top-y-PC R²): hidden_emb LOSES on every dataset (-0.07 to -0.22).
- P2 (top-DE genes): mixed (+0.077, +0.030, -0.047).
- P3 (phenocopy clustering): tied (|Δ|≤0.04).
- P4 (DE-direction): small consistent advantage (+0.01 to +0.05 AUROC).
- An earlier prototype showed hidden_emb beating x_pca by +0.10–0.15 R² on P2 — rejected for "self-attention leakage." The CV-based fix may be overcorrecting; ridge probes on leak-prevented embeddings is a particular methodological choice and the conclusion is sensitive to it.

Counting wins across (task, dataset): 3 clear losses, 4 ties, 5 small wins. This is not a clean null result. The conclusion that "TFM advantage lives in the in-context inference step rather than representation reshaping" rests on a weak signal and one model.

### 6.5 The "no biology-specific pretraining" claim
TabPFN's pretraining is on synthetic SCM-style tabular data, so this claim is technically correct. But the *featurization* uses gene co-expression PCA derived from the dataset's own logFC matrix, plus optionally ESM, BioGPT, etc. The PFN itself isn't biology-pretrained, but the pipeline as deployed contains biological priors. This nuance is not adequately conveyed.

---

## 7. Sample size / power on specific benchmarks — **MEDIUM severity**

- **CD4 GW**: 2 donors only; within-donor CV does not test cross-donor transfer; reported error bars mix donor and fold variance.
- **Zebrafish, fold 4 (72hpf)**: 6 perturbations in val. Reporting per-fold metrics with N=6 is not robust; 5-fold averages mix folds where N varies 6× (651 to 2300 rows).
- **OpenProblems**: 3 donors × 3 target cell types = 9 (donor, cell type) combinations; reporting "mean ± SEM" with N=9 is fragile, and SEMs of 0.04+ on Pearson Δ confirm this.

Bootstrap CIs across runs (rather than SEM across folds) would be more honest.

---

## 8. Untested foundation-model claims — **HIGH severity**

### 8.1 No cross-dataset generalization
The canonical foundation-model test is: train on dataset A, evaluate on B without retraining or refitting. The paper only tests within-dataset CV. The TFM weights *are* fixed across datasets, but PCA bases, gene embeddings, and contexts are all refit per dataset. This is *per-dataset in-context learning*, not zero-shot transfer. Without cross-dataset transfer evidence, "TFMs as a foundation baseline" remains a claim about transferability that has not been measured.

### 8.2 No true few-shot evaluation
"Data efficiency" (Fig 7) varies CV training fraction at 25/50/75/100%. Combined with the FPS finding that 25% can beat 100%, one would want true few-shot evaluation: n_context = 5, 10, 20, 50. This would directly test how much of the perturbation prior the pipeline actually captures.

### 8.3 No failure-mode / per-perturbation difficulty analysis
Standard practice for benchmark papers:
- Performance vs. perturbation effect size (do TFMs only work on large-effect perturbations?).
- Performance vs. target gene expression level / pleiotropy.
- Per-perturbation error distribution (long-tail or symmetric?).
- Are misses on the same perturbations across models (suggesting hard cases) or different (suggesting genuine model differences)?

None of this is reported.

---

## 9. Specific technical concerns — **LOW–MEDIUM severity**

### 9.1 Pseudobulk normalization choice
"Pooling before normalisation tightens the per-perturbation target estimate compared with averaging post-normalised guide pseudobulks" (Appendix A.2). This is a non-trivial methodological choice that affects all CD4 results. Robustness to this choice is not shown.

### 9.2 Cell-level context-cell-count sweep does not isolate the right question
Figure 4 shows TabICL/CatBoost(OT) degrade gracefully with reduced source context vs STACK. The relevant comparison is: TabICL with 10% source vs STACK with 100%, in *absolute* terms. Relative degradation is shown; absolute-vs-baseline at every fraction is not.

### 9.3 Discrimination score depends on the comparison space
Cosine-similarity-based separability of treated vs control cells depends on the embedding space. PCA-decomposition pipelines produce smoothed predictions concentrated in the top-variance directions, which may inflate discrimination relative to count-space generative pipelines (STACK). Comparing on a single discrimination score across pipelines that produce predictions in different geometric regimes is not necessarily fair.

### 9.4 cell-eval metrics treated as a black box
All cell-level metrics come from the `cell-eval` library. Whether these metrics systematically favor one prediction style over another (e.g., smoother predictions over noisier ones, low-rank over full-rank) is not discussed.

### 9.5 Bootstrap is run with `multirun -1` returning a single replicate
Appendix B.9 says they evaluate a single bootstrap replicate as "prediction" rather than reporting a distribution percentile. This is consistent with treating it as a noisy oracle, but Cole et al.'s formulation reports the 90th percentile of an error distribution — the chosen single-replicate framing makes the bootstrap appear stronger than it is in the percentile sense. The choice is defensible but should be flagged.

---

## 10. What is missing / would strengthen the paper

1. **Cross-dataset transfer experiment** (the key foundation-model test).
2. **Failure-mode analysis** across perturbation difficulty, effect size, and target gene properties.
3. **Statistical testing** for model rankings (paired bootstrap, fold-paired Wilcoxon).
4. **Hyperparameter search** on PRESAGE, scGPT, scLAMBDA per dataset.
5. **Reconciliation with Cole et al. 2026** on the same Essential datasets — head-to-head on the same metrics.
6. **kNN and target-gene-only baselines** for pseudobulk.
7. **Per-component CatBoost** to isolate the per-component regression effect.
8. **Cross-donor CV** on CD4 GW (LODO).
9. **Multi-modal fusion alternatives** beyond concatenation + PCA, given that current multi-modal fusion is a negative result.
10. **NMF follow-up** since NMF beats PCA — either in-paper or explicitly deferred with stronger language.
11. **STACK + OT pipeline** comparison (or TabICL without OT against STACK) for a fair cell-level comparison.
12. **TabICL hidden-state probing** (currently TabPFN-only).
13. **True few-shot context curves** (n_context = 5, 10, 20, 50).
14. **Explicit clarification of what is and isn't held out from the gene co-expression PCA** in the perturbation feature.
15. **Robustness of CD4 GW result to target choice** (currently flips between log1p-pseudobulk and DESeq2; this should be in the main text).

---

## Top-level take (summary for revision priority)

The paper makes a clean, well-motivated claim that frozen tabular foundation models with PCA decomposition match or beat domain-specific perturbation predictors. The pipeline is sensible and the ablations are above-average for the field. However, several methodological pillars need strengthening before the main claims are robust:

**Priority 1 (claim-load-bearing):**
- Statistical testing of headline rankings.
- Hyperparameter search on specialized baselines.
- Reconciliation with Cole et al. on the bootstrap-gap question.
- A fair STACK comparison (matched OT pipeline or matched lack thereof).

**Priority 2 (interpretation-load-bearing):**
- Multi-modal negative result needs to be either prominent or de-emphasized in framing — the current "buried positive" framing reads as confirmation bias.
- NMF > PCA result needs to be reconciled with "top-variance subspace is what matters" or the geometric story rewritten.
- FPS > full-context result: foreground rather than bury.
- Linear-probing mechanism conclusion needs more model coverage (TabICL) and stronger probes before claiming "in-context inference is the locus of advantage."

**Priority 3 (claim scope):**
- Cross-dataset transfer experiment to support "foundation model" framing.
- Cross-donor CD4 GW analysis or temper the "primary T cell" claims.
- Honest acknowledgment that "across biological scales" is across four prediction settings, not biological scales.
- DE-stats target instability on CD4 GW should appear in the main text, not the appendix.
