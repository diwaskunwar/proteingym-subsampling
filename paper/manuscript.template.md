---
title: "How much of ProteinGym do you need? Subsampling a protein fitness benchmark with valid error bars"
author:
  - |
    Diwas Kunwar\
    Independent researcher, Kathmandu, Nepal\
    `diwas.kunwar@gmail.com`
author-meta: "Diwas Kunwar"
keywords: [protein fitness prediction, deep mutational scanning, ProteinGym, benchmark subsampling, survey sampling, model evaluation]
date: "Preprint, 2 December 2026"
abstract: |
  ProteinGym ranks zero-shot protein fitness predictors by a single score computed over {{n_assays}} deep mutational scanning assays and {{total_variants_m}} million variants. Scoring all of it is slow for some model classes, so developers often evaluate on a subset while a model is being built, yet how far a subset's number sits from the official one has not been measured. This paper treats the official score as what it is, a stratified population mean over {{n_units}} protein-function cells in five equally weighted function types, and asks how to choose cells and how to estimate the full score from them. Using the public per-assay scores of {{n_models}} leaderboard models, every method is replayed on every model as if that model were new. A plain average over 40 random assays misses the official score by {{naive_plain_40}} Spearman (root-mean-square) and is biased upward by {{naive_bias_exact_mean}}. A stratified random sample of 40 cells, corrected with the published scores of other models, misses by {{rmse_diff_40}}, and its 95% interval keeps {{rand_cover_diff_lo}} to {{rand_cover_diff_hi}} coverage, including for a model class absent from the reference models; 80 cells give {{rmse_diff_80}}. Subsets learned from earlier models are more accurate on average for models that resemble those ({{fx_family_fixed_lo_40}} to {{fx_family_fixed_hi_40}} at 40 cells), but when learned from models that use no structure they underestimate structure-aware models by {{curve_w_absbias_10}} at 10 cells and {{curve_w_absbias_40}} at 40, their error does not fall steadily as the subset grows, and the error bars they can offer contain the truth for as few as {{fixed_cover_min}} of new models. Two checkpoints of one family compared on a shared sample of 40 cells must differ by about {{pair_fam_mdd_40}} to be told apart; 120 cells bring this to {{pair_fam_mdd_120}}. Leaving out the three largest cells cuts compute to {{cost_3_40}} of all variants at 40 cells with a bias of at most {{cost_maxbias_3_40}}. Code, sampling panels and all results are released.

  **Keywords:** protein fitness prediction; deep mutational scanning; ProteinGym; benchmark subsampling; survey sampling; model evaluation.
---

# Introduction

Deep mutational scanning (DMS) measures the effect of thousands of mutations of one protein in a single experiment [@fowler2014deep]. Collections of such experiments became the standard test for models that predict mutation effects without supervision [@hopf2017mutation; @riesselman2018deep]: 34 data sets on 21 proteins and a tRNA gene in 2017 [@hopf2017mutation], 41 scans in 2021 [@meier2021language], and {{n_assays}} substitution assays with {{total_variants_m}} million variants in ProteinGym [@notin2023proteingym], whose leaderboard now lists {{n_models_total}} zero-shot models. A model's place on that leaderboard is decided by one number, the average Spearman correlation aggregated over assays by a fixed rule.

Computing that number is cheap for a small protein language model and expensive for models that need an alignment, a structure or a long autoregressive pass for every protein, and for anything evaluated through a paid interface. During development the cost is multiplied by every checkpoint and ablation. Evaluating on a subset is therefore common. The 41 scans used to evaluate ESM-1v were split into a validation set of ten and a test set of the rest [@meier2021language]. Tranception used 10 of its 87 substitution assays as a validation set for architecture decisions [@notin2022tranception]. A 2026 fitness-prediction harness validates on 21 ProteinGym assays with distinct UniProt identifiers [@tan2026harness]. A 2026 benchmark of general-purpose language models scores 50 sampled variants per assay [@arora2026pgllm].

None of these subsets comes with a statement of how close its number is to the official score, and the question has not been studied for ProteinGym. Recent analyses ask a different question: how certain the full leaderboard is. ProteinGym reports, for every model, a bootstrap standard error of its difference to the best model [@notin2023proteingym]. A technical note by Dutta derives rank intervals and the smallest detectable gain for the same leaderboard [@dutta2026proteingym]. Trivedi and colleagues examine how the supervised leaderboard moves with the cross-validation split and the aggregation rule [@trivedi2026split], and Wang and Kollasch show that leaderboard rank says little about which model to trust for optimisation [@wang2026good]. All of them take the full benchmark as given.

Evaluating on part of a benchmark has been studied for language models. Perlitz and colleagues showed that rankings on HELM survive heavy subsampling [@perlitz2024efficient]. Anchor-point methods [@vivek2024anchor] and tinyBenchmarks [@maiapolo2024tinybenchmarks] go further and learn, from models already evaluated, a small fixed set of examples from which the full score can be predicted. Survey statistics offers a different route with a century of theory behind it: draw the subset at random by a known design, and the error of the estimate follows from the design alone, whatever the model being evaluated [@cochran1977sampling; @sarndal1992model; @neyman1934two]. Auxiliary information, here the published scores of earlier models, can then be used to shrink that error without giving up the guarantee [@sarndal1992model], an idea that has recently re-entered machine learning as prediction-powered inference [@angelopoulos2023prediction] and as a framework for efficient evaluation in computer vision [@fogliato2024framework].

This paper brings the two routes to ProteinGym and compares them on the same footing. Its contributions are as follows.

1. It writes the official ProteinGym score as a stratified population mean with very unequal weights per assay, and shows what this implies for subsets drawn in the usual way.
2. It measures, for every one of {{n_models}} leaderboard models treated as new, the error of random-sample estimators with and without auxiliary information, and verifies that their confidence intervals hold.
3. It builds continuous-score analogues of three learned fixed-subset methods and compares them with the random-sample estimators under three reference sets: one that lacks the model's own family, one restricted to earlier years, and one that lacks the model's whole class.
4. It quantifies what a shared subset can and cannot resolve when two models are compared, which is how subsets are used in ablations.
5. It accounts for compute cost, which is concentrated in a handful of very large assays.

All analyses use only the public per-assay score tables, run in a few minutes on a laptop, and are released with a small tool that draws sampling panels and turns the scores of a new model on a panel into an estimate with an interval.

# Background

## How ProteinGym aggregates

For each assay ProteinGym computes a metric between model scores and measurements; Spearman correlation is the headline. Assays are then averaged in three steps [@notin2023proteingym]: within each pair of UniProt identifier and function type, over UniProt identifiers within each function type, and over the five function types (activity, binding, expression, organismal fitness and stability). The first step stops a protein that was assayed several times from counting several times; the last gives every function type the same say, however many assays it holds.

## Uncertainty of the full leaderboard

Benchmarking of variant effect predictors against DMS data has long reported rank-based comparisons and resampling [@livesey2020using; @livesey2023updated; @livesey2025variant]. For ProteinGym, the leaderboard gives each model the bootstrap standard error of its difference to the top model [@notin2023proteingym]. Dutta's note adds marginal and simultaneous rank intervals and a power analysis, and concludes that the smallest gain over the leader detectable at 80% power is about 0.015 to 0.020 [@dutta2026proteingym]. These results describe how much the full benchmark can say about new proteins. The present paper asks how well a part of the benchmark reproduces the whole; the two errors add, and Section 5.3 puts them side by side.

## Learned subsets

Anchor-point selection clusters evaluation examples by how models behave on them and keeps one representative per cluster [@vivek2024anchor]. tinyBenchmarks fits an item response theory model to past models' item-level results, selects anchors in the space of item parameters and uses the fitted model to predict a new model's performance on all remaining items [@maiapolo2024tinybenchmarks]. Both rest on the assumption that a new model relates to the items in the way past models did.

## Design-based estimation

In design-based inference the population is fixed and the only randomness is which units were drawn [@cochran1977sampling]. For stratified simple random sampling the weighted mean of stratum sample means is unbiased, and its variance is known in closed form. If a variable $x$ is known for every unit of the population and correlates with the variable of interest $y$, the difference estimator adds the known population mean of $x$ and subtracts its sample mean; it stays exactly unbiased for any fixed $x$ and its variance depends on $y - x$ instead of $y$ [@sarndal1992model]. The regression estimator fits the coefficient of $x$ on the sample and is approximately unbiased [@cochran1977sampling; @sarndal1992model]. Allocation of the sample across strata in proportion to weight times standard deviation minimises the variance for a given size [@neyman1934two].

# Data

The analysis uses the ProteinGym repository at commit `144fe22` of 24 March 2026, which holds the tables of release v1.3 [@notin2023proteingym]. For the zero-shot substitution benchmark the repository holds one table per metric with the score of every model on every assay, for Spearman correlation, AUC, MCC, NDCG and top-K recall, together with an assay reference file that gives the number of variants, the source study and the function type of each assay. The Spearman table lists {{n_models_total}} models on {{n_assays}} assays of {{n_proteins}} proteins. One model, {{incomplete_model}}, has no score on {{incomplete_missing}} assays and is left out, since its official score is computed on a different set of assays. The remaining {{n_models}} models span {{year_min}} to {{year_max}} ({{year_counts}}).

The type of each model (single sequence, alignment-based, structure-aware and their combinations) is taken from the leaderboard, and its year from the reference the leaderboard cites; three models whose reference carries no year were dated by hand (Appendix C). Models are grouped into {{n_families}} families, where a family collects checkpoints that differ only in size, ensembling or one hyper-parameter, such as the six ESM-2 sizes. Of these, {{n_multi_families}} have more than one member. For the regression estimator, models are also placed in three classes: {{n_structure}} structure-aware, {{n_msa_only}} alignment-based without structure, and {{n_sequence_only}} single-sequence.

As a check on the reading of the aggregation rule, the official score of every model was recomputed from the per-assay table. All {{n_reproduced}} of {{n_models}} agree with the leaderboard to the three decimals it prints, for each of the five metrics (Table 9).

# Methods

## The target

Call a pair of UniProt identifier and function type a *cell*. There are $N = {{n_units}}$ cells; {{n_multi_assay_units}} of them hold more than one assay, at most {{max_units_assays}}. Cells fall into $H = 5$ strata by function type, with $N_h$ cells in stratum $h$. For a given model let $y_u$ be the mean of its per-assay metric over the assays of cell $u$. The official score is

$$\theta \;=\; \sum_{h=1}^{H} W_h \,\bar Y_h, \qquad \bar Y_h = \frac{1}{N_h}\sum_{u \in U_h} y_u, \qquad W_h = \frac{1}{5}.$$

This is a stratified population mean in which a cell of stratum $h$ has weight $W_h / N_h$. The target of every method below is $\theta$ itself, the number the leaderboard would print, and not the performance on proteins outside the benchmark.

## Samples

A *subset* is a set of cells; scoring a cell means scoring all variants of all its assays. Four ways of drawing $n$ units are compared.

- *Random assays, plain average.* Draw $n$ assays uniformly and average their scores.
- *Random assays, nested average.* Draw $n$ assays uniformly and apply ProteinGym's three-step rule to whatever is present, averaging over the function types that happen to be represented.
- *Stratified, proportional.* Draw $n_h \propto N_h$ cells from each function type by simple random sampling without replacement.
- *Stratified, equal or planned.* As above with the same $n_h$ in every stratum, or with the planned allocation of Section 4.4.

Every stratum receives at least two cells when $n \ge 10$, so that a variance can be estimated.

## Estimators

Let $s_h$ be the sample in stratum $h$, $n_h$ its size, $f_h = n_h/N_h$, and $\bar y_h$ the sample mean. Three estimators are computed from a stratified sample.

*Weighted mean.* $\hat\theta_{\mathrm{M}} = \sum_h W_h \bar y_h$, unbiased, with variance $\sum_h W_h^2 (1-f_h) S_h^2 / n_h$, where $S_h^2$ is the variance of $y$ over the cells of stratum $h$ [@cochran1977sampling].

*Difference.* Let $x_u$ be the consensus score of cell $u$, the mean over reference models of their score on that cell, which is public for all {{n_units}} cells. Then

$$\hat\theta_{\mathrm{D}} = \sum_h W_h \left[\bar y_h + \left(\bar X_h - \bar x_h\right)\right],$$

where $\bar X_h$ is the mean of $x$ over all cells of the stratum and $\bar x_h$ its mean over the sample. The estimator is exactly unbiased whatever the relation between the new model and the reference models, and its variance is that of the weighted mean with $y$ replaced by $e = y - x$ [@sarndal1992model].

*Regression.* Let $\mathbf{x}_u$ hold three consensus scores, one each over the single-sequence, alignment-based and structure-aware reference models. Then

$$\hat\theta_{\mathrm{R}} = \sum_h W_h \left[\bar y_h + \left(\bar{\mathbf X}_h - \bar{\mathbf x}_h\right)^{\!\top} \hat{\mathbf b}\right], \qquad \hat{\mathbf b} = \Big(\sum_h a_h \mathbf S_{xx,h}\Big)^{-1} \sum_h a_h \mathbf S_{xy,h}, \quad a_h = \frac{W_h^2 (1-f_h)}{n_h},$$

with $\mathbf S_{xx,h}$ and $\mathbf S_{xy,h}$ the sample covariances within stratum $h$. This is the combined regression estimator with the pooled coefficient that minimises the variance [@cochran1977sampling]. A reference class enters only if it holds at least two reference models. The fitted coefficient lets the data decide which class of earlier models the new model resembles.

Variances are estimated by the usual plug-in formula with sample variances of $y$ or of the residuals. For the regression estimator each residual is divided by one minus its leverage before squaring, the correction known as HC3 [@mackinnon1985some], because residuals of a coefficient fitted on the same small sample are too small. Intervals use the $t$ distribution with $\sum_h (n_h - 1)$ degrees of freedom, less the number of fitted coefficients.

## Planning the allocation

The allocation $n_h$ minimises $\sum_h W_h^2 \tilde S_h^2 / n_h$ [@neyman1934two], where $\tilde S_h^2$ is a forecast of the residual variance in stratum $h$: for each reference model the variance of its score minus the consensus of the other reference models, averaged over reference models. The integer problem is solved greedily, which is exact for this objective. No score of the new model is used.

## Fixed subsets learned from reference models

Three continuous-score analogues of the learned-subset methods are built. They are analogues, not reimplementations: the original methods work on per-example correctness, whereas the unit here is a cell with a real-valued score.

- *Weighted anchors*, after @vivek2024anchor. Cells are embedded by the first ten principal components of the reference models' cell scores, clustered into $n$ groups by weighted $k$-means, and the cell nearest each centre is kept with the total benchmark weight of its cluster. The estimate is the weighted sum of the new model's scores on the anchors.
- *Factor model*, after @maiapolo2024tinybenchmarks. A low-rank factor model is fitted to the reference scores after removing cell and model means. The new model's factor scores are estimated by least squares on the same anchors, every other cell is imputed, and the imputed cells are aggregated with the true weights. The rank is chosen by cross-validation over reference models.
- *Regression proxy.* Cells are added greedily so that a ridge regression on their scores predicts the full score of the reference models with the smallest leave-one-model-out error; the fitted regression is applied to the new model.

Each method is deterministic given the reference models. Each can also report an error bar without access to the full benchmark: the error it shows on the reference models, in sample for the anchors, cross-validated for the factor model and leave-one-out for the proxy. A stricter version holds out whole families of reference models together. A new model is counted as covered when its true error is within 1.96 times this error.

## Reference sets

The reference models are what a developer would have at hand. Three settings are used.

- *Unseen family.* All models outside the target's family ({{refs_family}} models). All {{n_targets_family}} models serve as targets. This removes near-duplicates of the target and is the main setting.
- *Earlier years only.* All models whose year precedes the target's. Targets are the {{n_targets_temporal}} models of 2022 to 2025; they have {{refs_temporal}} reference models.
- *New model class.* Targets are the {{n_targets_type}} structure-aware models; the reference set is the {{refs_type}} models that use no structure. This mimics the arrival of a class of model that behaves differently across function types.

## Measures

For each target model and budget, random-sample estimators are evaluated over {{mc_draws}} independent samples (2,000 in the comparison across reference sets); for the weighted mean and the difference estimator the exact design variance is also computed, and agrees. Reported are the bias, the root-mean-square error (RMSE) over samples and models, the share of nominal 95% intervals that contain $\theta$, and the rank error: the absolute difference between the leaderboard rank implied by the estimate and the true rank, both taken among the other {{n_models_minus1}} models. A fixed subset yields one error per model; its RMSE is taken over models.

## Two models on one subset

When two models $A$ and $B$ are scored on the same stratified sample, the estimate of $\theta_A - \theta_B$ is the weighted mean of the per-cell differences, and its variance follows from the same formula applied to $y_A - y_B$. This is the paired analysis recommended for model evaluations in general [@miller2024adding]. For all {{n_pairs}} pairs of models the standard error of this estimate is computed for equal allocation, together with the probability that the subset orders the pair as the full benchmark does and the smallest difference detectable with 80% power at the two-sided 5% level, 2.8 standard errors. The normal approximation behind the ordering probability was checked by simulation on {{pair_check_n}} random pairs (mean absolute deviation {{pair_check_mean}}).

## Compute cost

Cost is counted in variants to be scored. A cell that is very expensive can be left out of the sampling frame and its score predicted by the same expression the difference estimator uses, the consensus plus the mean sample residual of its stratum. The estimator is then no longer design-unbiased; its bias equals the stratum weight times the left-out share of the stratum times the difference between the mean residual of sampled and left-out cells (Appendix A), and is reported as realised for every model. The variance estimate receives an allowance for the predicted cells.

## The benchmark's own sampling error

If the cells of the benchmark are themselves regarded as a sample of the proteins that could have been assayed, the full-benchmark score has standard error $\mathrm{SE}_{\mathrm{full}} = (\sum_h W_h^2 S_h^2 / N_h)^{1/2}$. A subset adds its subsampling variance, so the total standard error is inflated by the factor $(1 + \mathrm{Var}_{\mathrm{sub}}/\mathrm{SE}_{\mathrm{full}}^2)^{1/2}$. This factor is used to judge when a subset is large enough.

## Software

The analysis is written in Python with NumPy [@harris2020array], pandas [@mckinney2010data], SciPy [@virtanen2020scipy] and scikit-learn [@pedregosa2011scikit], and the figures are drawn with Matplotlib [@hunter2007matplotlib]; the versions used are listed in the repository. The released package contains the pinned input tables, a test suite that includes full enumeration of all samples of a small population to confirm unbiasedness and the variance formulas, and scripts that regenerate every table, figure and number in this paper; the numbers in the text are filled in from the results files by script.

# Results

## The official score weights assays very unequally

Table 1 and Figure 1 show the five function types. Because each type carries one fifth of the score, a binding cell weighs {{w_binding}} and a stability cell {{w_stability}}, a ratio of {{w_ratio}}. If all cells were equally variable, the {{n_units}} cells would therefore be worth about {{kish}} equally weighted ones (Kish's effective sample size [@kish1965survey]). Stability holds {{stab_cells_share}} of the cells and {{stab_variant_share}} of the variants; binding holds {{bind_cells_share}} of the cells and {{bind_variant_share}} of the variants. Sixty-four of the 66 stability assays come from one study [@tsuboyama2023mega].

Compute is more concentrated still. The median cell has {{cost_median_unit}} variants. The largest, which holds the two assays of protein G domain B1 (the larger one from Olson and colleagues [@olson2014comprehensive]), has {{cost_top1_variants}}, which is {{cost_top1}} of the benchmark. The three largest cells ({{cost_top3_names}}) hold {{cost_top3}} of all variants and the ten largest {{cost_top10}}.

{{table_structure}}

Table: The benchmark by function type. A cell is a pair of protein and function type; every function type carries one fifth of the official score.

![Share of cells and of variants by function type. Each type carries 20% of the score, so cells of small types weigh more, and the types that cost most to score are not the ones that hold most cells.](figures/fig1_structure.png){width=88%}

## Subsets as they are usually drawn

A plain average over assays does not estimate the official score even when all {{n_assays}} assays are used: it is higher by {{naive_bias_exact_mean}} on average over models, higher for {{naive_bias_n_positive}} of {{n_models}} models, and off by between {{naive_bias_exact_min}} and +{{naive_bias_exact_max}} (the largest for {{naive_bias_max_model}}). The many stability and organismal-fitness assays dominate the plain average, and models differ in how well they do on them. A random subset inherits this bias and adds noise (Table 2): at 40 assays the RMSE is {{naive_plain_40}}, at 150 assays it is still {{naive_plain_150}}, and it cannot fall below {{naive_floor}}, the root-mean-square of the bias over models.

Applying the nested rule to a random subset removes most of the bias but not the noise, and small subsets often miss a function type altogether: {{naive_missing_10}} of 10-assay subsets, {{naive_missing_20}} of 20-assay subsets and {{naive_missing_40}} of 40-assay subsets lack at least one of the five types, usually binding or expression, and the average is then taken over the types that remain.

Stratifying by function type fixes both problems. Allocation matters: equal allocation has {{equal_vs_prop_40}} less variance than proportional allocation at 40 cells and {{equal_vs_prop_80}} less at 80, because proportional allocation gives the small, heavily weighted types too few cells. The allocation planned from reference models is close to equal (Appendix B).

{{table_naive}}

Table: Root-mean-square error of the estimated official score (Spearman) over {{n_models}} models, by how the subset is drawn and analysed. $n$ is the number of assays for the first two rows and of cells for the others.

## Designed samples and auxiliary information

The scores of other models explain a large part of what a new model does on a cell: across budgets the difference estimator has {{var_red_diff_range}} less variance than the weighted mean on the same samples (Table 3, Figure 2a). At 40 cells its RMSE is {{rmse_diff_40}}, against {{rmse_mean_40}} for the weighted mean and {{naive_plain_40}} for 40 random assays averaged plainly, a {{naive_over_diff_var_40}}-fold difference in mean squared error. A designed sample of 20 cells analysed this way ({{rmse_diff_20}}) is as accurate as a plain average of 80 random assays ({{naive_plain_80}}).

The regression estimator needs enough cells to fit its coefficients. Below 20 cells it is worse than the difference estimator; at 20 the two are equal; at 40 it has {{var_red_reg_vs_diff_40}} less variance and at 80, {{var_red_reg_vs_diff_80}} less. The weighted mean and the difference estimator are unbiased in theory, and the simulation agrees: over {{bias_cases}} combinations of model, budget and estimator the largest simulated bias is {{bias_max_abs}}, and {{bias_share_z196}} of the standardised biases exceed 1.96 in absolute value, as chance alone would give. The bias of the regression estimator is at most {{max_bias_reg_40plus}} from 40 cells on.

{{table_estimators}}

Table: Random-sample estimators with unseen-family reference models: error, mean half-width of the 95% interval, share of intervals that contain the official score (overall and for the worst model), and mean absolute error in leaderboard rank. {{mc_draws}} samples per model and budget.

In terms of budget, a 95% half-width of 0.03 needs about {{need_mean_03}} cells with the weighted mean and {{need_diff_03}} with either assisted estimator; 0.02 needs {{need_mean_02}}, {{need_diff_02}} and {{need_reg_02}}; and 0.01 needs {{need_mean_01}}, {{need_diff_01}} and {{need_reg_01}} of the {{n_units}} cells (Table 4). Rank is recovered only roughly from small samples: with 40 cells the rank implied by the difference estimator is off by {{rank_diff_40}} places on average, and with 80 cells the regression estimator's is off by {{rank_reg_80}}, which is unsurprising when neighbours on the leaderboard differ by {{adj_gap_median}} at the median.

{{table_budget}}

Table: Smallest number of cells, on the grid 10, 15, 20, 30, 40, 60, 80, 100, 120, 150, at which 1.96 times the RMSE falls below the target half-width.

How precise is precise enough? The full benchmark, regarded as a sample of proteins, has a standard error of {{se_full_median}} for the median model ({{se_full_min}} to {{se_full_max}}). A 40-cell sample with the difference estimator inflates this by {{infl_diff_40}}, an 80-cell sample by {{infl_diff_80}} and a 120-cell sample by {{infl_diff_120}}; the inflation drops below 25% at {{infl_diff_n25pct}} cells and below 10% at {{infl_diff_n10pct}}. Beyond roughly that size a subset is limited less by what was left out than by the benchmark itself.

![(a) Error of the estimated official score against the number of cells scored, over {{n_models}} models. The upper horizontal line is the median sampling error of the full benchmark, the lower one the median gap between neighbours on the leaderboard. (b) Share of nominal 95% intervals that contain the official score.](figures/fig2_error_coverage.png){width=100%}

## The intervals hold

Coverage of the nominal 95% interval is {{cov_mean_lo}} to {{cov_mean_hi}} for the weighted mean and {{cov_diff_lo}} to {{cov_diff_hi}} for the difference estimator across all budgets (Figure 2b). For the regression estimator it is {{cov_reg_20}} at 20 cells, {{cov_reg_40}} at 40 and {{cov_reg_80}} at 80; without the leverage correction it would be lower. Coverage for the least favourable single model is {{covmin_diff_40}} for the difference estimator and {{covmin_reg_40}} for the regression estimator at 40 cells. The same holds when only earlier models serve as reference (Appendix B) and for a new model class (next section). The practical rule that follows is to use the difference estimator below 40 cells and the regression estimator from 40 cells on.

## Learned fixed subsets: more accurate for familiar models, unreliable for new ones

Table 5 compares the three fixed-subset methods with the random-sample estimators. When the reference set lacks only the target's own family, the learned subsets are the more accurate on average. At 40 cells their RMSE is {{fx_family_p_40}} (proxy), {{fx_family_f_40}} (factor model) and {{fx_family_w_40}} (anchors) against {{fx_family_reg_40}} for the regression estimator, an advantage of up to {{fixed_gain_family_40}}. At 80 cells the methods are level.

The advantage shrinks when only earlier models are available. For the same {{n_targets_temporal}} target models, moving from the unseen-family to the earlier-years reference set changes the proxy's RMSE by {{degrade_p_20}} at 20 cells, {{degrade_p_40}} at 40 and {{degrade_p_80}} at 80, and the regression estimator's by {{degrade_reg_20}}, {{degrade_reg_40}} and {{degrade_reg_80}}. At 40 cells the three fixed subsets remain somewhat ahead ({{fx_temporal_f_40}} to {{fx_temporal_p_40}} against {{fx_temporal_reg_40}}); at 80 cells the proxy is behind ({{fx_temporal_p_80}} against {{fx_temporal_reg_80}}). Single models are missed by much more than the average suggests: the largest error of the proxy is {{fx_temporal_mp_20}} at 20 cells and {{fx_temporal_mp_40}} at 40.

{{table_fixed}}

Table: Root-mean-square error over target models for three fixed subsets learned from reference models and for two random-sample estimators, and the mean signed error of the fixed subsets. Random-sample estimators have no systematic error by construction.

For a new model class the fixed subsets behave erratically (Figure 3). Learned from the {{refs_type}} models that use no structure and applied to the {{n_targets_type}} structure-aware models, the weighted anchors underestimate the official score at {{curve_w_neg_count}} of {{curve_n_sizes}} subset sizes, by {{curve_w_absbias_10}} on average at 10 cells, {{curve_w_absbias_25}} at 25 and {{curve_w_absbias_40}} at 40. An error of 0.02 is the distance between the third and the seventh model on the current leaderboard ({{theta_rank3}} and {{theta_rank7}}). The factor model errs in the same direction by less ({{curve_f_absbias_10}} at 10 cells, {{curve_f_absbias_40}} at 40). Error does not fall steadily with size: adding five cells increased the RMSE in {{curve_w_increases}} of {{curve_steps}} steps for the anchors, {{curve_f_increases}} for the factor model and {{curve_p_increases}} for the proxy, for example from {{curve_w_rmse_20}} at 20 cells to {{curve_w_rmse_25}} at 25 for the anchors. The error of the random-sample estimators falls at every step, by construction.

This does not make the fixed subsets inaccurate on average in this setting. The factor model has a lower RMSE than the difference estimator at {{curve_f_beats_random}} of the {{curve_n_sizes}} sizes and the proxy at {{curve_p_beats_random}}. What they lack is a way to know when they are wrong (Table 6). The proxy's leave-one-model-out error at 40 cells is {{fx_family_cal_p_40}}; its actual error on an unseen family is {{fx_family_p_40}}, {{proxy_cal_ratio_40}} times larger. Holding out whole families during calibration barely helps ({{fx_family_calg_p_40}}), most likely because the subset itself was selected on all reference models. An interval of 1.96 such errors contains the truth for {{fixed_cover_proxy_lo}} to {{fixed_cover_proxy_hi}} of models across settings and sizes. The anchors and the factor model are roughly calibrated for familiar models ({{fx_family_in_w_40}} and {{fx_family_ing_f_40}} at 40 cells) and fail for a new class at some sizes and not others ({{fx_type_in_w_20}} and {{fx_type_ing_f_20}} at 20 cells, {{fx_type_in_w_40}} and {{fx_type_ing_f_40}} at 40). The random-sample intervals contain the truth for {{rand_cover_diff_lo}} to {{rand_cover_diff_hi}} of samples (difference) and {{rand_cover_reg_lo}} to {{rand_cover_reg_hi}} (regression) in every setting.

{{table_fixed_cover}}

Table: Share of cases in which a nominal 95% error bar contains the official score. For fixed subsets the error bar is 1.96 times the method's error on reference models (in sample for anchors; cross-validated with whole families held out for the factor model and the proxy) and the share is over target models. For random samples it is the share of samples, averaged over models.

![Fixed subsets learned from the {{refs_type}} models that use no structure, applied to the {{n_targets_type}} structure-aware models. (a) Mean signed error. (b) Root-mean-square error; the grey curve is the difference estimator on a random sample of the same size.](figures/fig3_fixed_subsets.png){width=100%}

## Comparing two models on a shared subset

Ablations compare two models on the same subset, and the comparison is more precise than either score because cell difficulty cancels. Table 7 gives the precision for all pairs of leaderboard models, for the {{n_pairs_family}} pairs within a family, which stand in for checkpoints of one project, and for the {{n_pairs_adjacent}} pairs of neighbours on the leaderboard.

For two models of one family, the standard error of the difference is {{pair_fam_se_20}} on 20 cells, {{pair_fam_se_40}} on 40, {{pair_fam_se_80}} on 80 and {{pair_fam_se_120}} on 120. The smallest difference detectable with 80% power is therefore {{pair_fam_mdd_20}}, {{pair_fam_mdd_40}}, {{pair_fam_mdd_80}} and {{pair_fam_mdd_120}}. Members of a family differ by {{fam_gap_median}} at the median (interquartile range {{fam_gap_q1}} to {{fam_gap_q3}}), so a 40-cell subset separates {{pair_fam_res_40}} of such pairs at the 95% level and orders {{pair_fam_pc_40}} of them correctly. Differences of 0.005 to 0.01 are below what even 80 cells can detect.

Neighbours on the leaderboard cannot be separated by any subset: with 120 cells {{pair_adj_pc_120}} are ordered correctly, where a coin gives 50%. This is not a weakness of subsets alone. With all {{n_units}} cells and the benchmark's own sampling error, only {{pair_adj_resolved_full}} of neighbouring pairs differ significantly, in line with Dutta's finding for the top of the leaderboard [@dutta2026proteingym].

{{table_pairs}}

Table: Two models scored on one stratified sample with equal allocation. Standard error of the estimated difference of official scores, smallest difference detectable with 80% power at the 5% level, share of pairs the subset orders as the full benchmark does, and share whose true difference exceeds 1.96 standard errors.

![Probability that a shared stratified sample orders two models as the full benchmark does, against their true difference, for all {{n_pairs}} pairs of leaderboard models.](figures/fig4_pairs.png){width=88%}

## Compute cost

A stratified sample of 40 cells is {{unit_share_40}} of the cells but {{cost_0_40}} of the variants in expectation, because binding cells are both heavily sampled and large (Table 8, Figure 5). Leaving the single largest cell out of the frame and predicting it brings the expected cost to {{cost_1_40}}; leaving out the three largest brings it to {{cost_3_40}}, a {{cost_saving_3_40}}-fold saving, with no change in RMSE ({{cost_rmse_3_40}}). The price is a bias that sampling cannot detect: over the {{n_models}} models its root mean square is {{cost_rmsbias_3_40}} and its largest value {{cost_maxbias_3_40}}, small beside the sampling error at these sizes, and coverage stays at {{cost_cover_3_40}}. Leaving out ten cells saves little more ({{cost_10_40}}); the bias then reaches {{cost_maxbias_10_40}} for one model, and coverage for the worst-affected model falls to {{cost_mincover_10_80}} at 80 cells. Three to five cells is a sensible limit.

{{table_cost}}

Table: Cost and accuracy of the difference estimator when the most expensive cells are never scored but predicted. Bias is the mean error over samples for each model; its root mean square and maximum are over the {{n_models}} models.

![Root-mean-square error against the expected share of all variants that must be scored, for samples of 20, 40 and 80 cells, when the costliest cells are left out and predicted.](figures/fig5_cost.png){width=88%}

## Other metrics

The same analysis for ProteinGym's other four metrics gives the same picture (Table 9). The consensus of other models removes {{metric_varred_lo}} to {{metric_varred_hi}} of the subsampling variance for Spearman, AUC, MCC and top-K recall, and {{metric_varred_NDCG}} for NDCG. Relative to the spread of scores across models, 40 cells give an error of {{metric_ratio_Spearman}} standard deviations for Spearman and {{metric_ratio_Top_recall}} for top-K recall, the metric on which models are packed most closely.

{{table_metrics}}

Table: The five ProteinGym metrics. All official scores are reproduced; errors are in the units of each metric.

# Recommendations

For anyone who evaluates on part of ProteinGym, the results suggest the following.

1. Do not average random assays. Sample cells within function types with about the same number from each, and combine the stratum means with the benchmark's own weights.
2. Use the published per-assay scores of other models as auxiliary information: the difference estimator below 40 cells, the regression estimator on class-wise consensus scores from 40 cells on. Report the interval with the estimate.
3. Choose the budget from Table 4. Past about {{infl_diff_n10pct}} cells the subset adds less than 10% to the uncertainty the full benchmark already has.
4. Compare checkpoints on the same sample and report the paired difference with its standard error. On 40 cells, a difference under about {{pair_fam_mdd_40}} between related models is not evidence of anything.
5. Leave out the three largest cells and let the estimator predict them. Do not leave out more than five.
6. A subset learned from earlier models is a reasonable development proxy for a new member of an existing family. Its output should not be reported as a ProteinGym score, and the error it shows on earlier models should not be read as its error on a new one.
7. Draw a fresh sample, with a published seed, for any number that will be reported, so that models are not tuned to one panel.

The released tool implements items 1, 2 and 5 and ships with panels of 20, 40 and 80 cells.

# Limitations

The study is retrospective. Every model is replayed as new against tables that already contain it, and reference sets are reconstructed from families, years and classes. Years are those of the references cited by the leaderboard and are coarse; families are defined by name, so some related models from different families remain in each other's reference sets.

The sampling unit is the cell. The public tables give one score per model and assay, not per variant, so subsampling variants within assays, which is what makes language-model evaluation affordable in PG-LLM [@arora2026pgllm], could not be studied; it would combine naturally with the design used here as a second sampling stage. Cost is counted in variants and ignores sequence length and per-protein overheads such as building an alignment.

The fixed-subset methods are continuous-score analogues, built for this study, of published methods designed for per-example correctness, with default choices that were not tuned; better variants may exist. The conclusions drawn about them concern properties that follow from being fixed and learned, which tuning does not remove.

The target throughout is the official score of one benchmark version. Nothing here says how well ProteinGym predicts performance on other proteins; that is the subject of Dutta's note [@dutta2026proteingym]. The benchmark's own sampling error, used as a yardstick in Section 5.3, treats cells as a random sample of proteins, which they are not.

Only the zero-shot substitution benchmark was analysed. The indel, supervised and clinical benchmarks have other structures and fewer models.

# Conclusion

The ProteinGym score is a weighted mean over a finite population of protein-function cells, and classical sampling theory applies to it directly. A stratified random sample of a fifth of the cells, read through the scores that earlier models obtained on the same cells, recovers the official score to about {{rmse_diff_40}}, with an interval that keeps its coverage even for a class of model absent from the reference set, at a tenth of the compute once three very large cells are set aside. Learned fixed subsets can be more accurate for models like those they were learned from, but they cannot tell when a model is not like those. For day-to-day development the most useful number may be the least flattering one: on 40 cells, two related checkpoints must differ by nearly 0.03 before the subset can tell them apart.

# Declarations {-}

**Data and code availability.** The input tables are those of the public ProteinGym repository (MIT licence) at commit `144fe22`. The code, the pinned tables, all result files, the sampling panels and the scripts that regenerate this manuscript are available at https://github.com/diwaskunwar/proteingym-subsampling.

**Author contributions.** D.K. is the sole author and is responsible for all parts of the work.

**Use of AI tools.** An AI model (Claude, Anthropic) was used throughout this work: to help select and scope the question, to write the analysis code and its tests, and to draft and edit the text. The author directed the work, reviewed the methods, re-ran the full pipeline, checked the results against the released tables and takes full responsibility for the content. Every reference was checked against the record of its publisher, proceedings or repository.

**Funding.** No funding was received for this work.

**Competing interests.** The author declares none.

\bibliography{references}

# Appendix A. Derivations {-}

**Variance of the weighted mean and of the difference estimator.** Under stratified simple random sampling without replacement the stratum sample means are independent and $\mathrm{Var}(\bar y_h) = (1-f_h) S_h^2 / n_h$ with $S_h^2 = (N_h - 1)^{-1}\sum_{u\in U_h}(y_u - \bar Y_h)^2$, so $\mathrm{Var}(\hat\theta_{\mathrm M}) = \sum_h W_h^2 (1-f_h) S_h^2/n_h$. The difference estimator equals $\sum_h W_h (\bar X_h + \bar e_h)$ with $e = y - x$; since $\bar X_h$ is a constant, its expectation is $\sum_h W_h(\bar X_h + \bar E_h) = \theta$ and its variance is the same expression with $S_h^2$ computed from $e$. Both statements were confirmed by enumerating all samples of a small population in the test suite.

**Paired comparison.** The difference of two weighted means computed on the same sample is the weighted mean of $d_u = y_{A,u} - y_{B,u}$, so its variance is $\sum_h W_h^2(1-f_h)S_{d,h}^2/n_h$. With standard error $\sigma$ and true difference $\Delta$, the probability of the correct sign under the normal approximation is $\Phi(|\Delta|/\sigma)$ and the difference detectable with power 0.8 at two-sided level 0.05 is $(z_{0.975}+z_{0.8})\,\sigma = 2.80\,\sigma$.

**Bias when cells are left out.** Let stratum $h$ have $k_h$ cells $C_h$ that are never sampled and $M_h = N_h - k_h$ that can be. Predict each left-out cell by $x_u + \bar e_{s_h}$. The estimator of the stratum's contribution is then $W_h(\bar X_h + \bar e_{s_h})$, with $\bar X_h$ over all $N_h$ cells, and its error is

$$W_h\left(\bar e_{s_h} - \bar E_{R_h}\right) \;+\; W_h \frac{k_h}{N_h}\left(\bar E_{R_h} - \bar E_{C_h}\right),$$

where $\bar E_{R_h}$ and $\bar E_{C_h}$ are the mean residuals over the sampled-from and the left-out cells. The first term is ordinary sampling error with variance $W_h^2(1 - n_h/M_h)S_{e,R_h}^2/n_h$. The second is a fixed bias that the sample carries no information about. The variance estimate is increased by $(W_h/N_h)^2 k_h s_{e,h}^2 (1 + k_h/M_h)$ as an allowance, which treats the left-out residuals as if they were drawn from the same distribution as the others.

**Sampling error of the full benchmark.** If the $N_h$ cells of stratum $h$ are an independent sample from a large population with variance $\sigma_h^2$, then $\mathrm{Var}(\theta) = \sum_h W_h^2\sigma_h^2/N_h$, estimated by replacing $\sigma_h^2$ with $S_h^2$. For a subsample analysed by the weighted mean, the total variance is $\sum_h W_h^2 S_h^2/n_h$: the finite-population correction and the benchmark's own variance add up to the variance of a benchmark of the subsample's size.

# Appendix B. Additional results {-}

{{table_alloc}}

Table: Allocations and the exact RMSE of the weighted mean. The planned allocation here minimises the forecast variance of the weighted mean; function types are in the order activity, binding, expression, organismal fitness, stability.

{{table_temporal}}

Table: Random-sample estimators for the {{n_temporal_targets}} models of 2022 to 2025 when only models of earlier years serve as reference.

{{table_aux}}

Table: Choice of auxiliary variables for the regression estimator (unseen-family reference models): the consensus alone, the three class-wise consensus scores used in the main text, and the consensus plus three principal components of the reference models' cell scores, centred within function type.

# Appendix C. Models {-}

Years were set by hand for PoET (2023, the leaderboard reference links the NeurIPS 2023 proceedings) and for the two ESM C checkpoints (2024, the year of the ESM Cambrian release). The table lists the {{n_families}} families of the {{n_models}} models analysed.

{{table_families}}

Table: Model families.
