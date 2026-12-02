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
  ProteinGym ranks zero-shot protein fitness predictors by a single score computed over 217 deep mutational scanning assays and 2.47 million variants. Scoring all of it is slow for some model classes, so developers often evaluate on a subset while a model is being built, yet how far a subset's number sits from the official one has not been measured. This paper treats the official score as what it is, a stratified population mean over 200 protein-function cells in five equally weighted function types, and asks how to choose cells and how to estimate the full score from them. Using the public per-assay scores of 96 leaderboard models, every method is replayed on every model as if that model were new. A plain average over 40 random assays misses the official score by 0.031 Spearman (root-mean-square) and is biased upward by 0.015. A stratified random sample of 40 cells, corrected with the published scores of other models, misses by 0.014, and its 95% interval keeps 94.2% to 94.7% coverage, including for a model class absent from the reference models; 80 cells give 0.008. Subsets learned from earlier models are more accurate on average for models that resemble those (0.008 to 0.011 at 40 cells), but when learned from models that use no structure they underestimate structure-aware models by 0.040 at 10 cells and 0.020 at 40, their error does not fall steadily as the subset grows, and the error bars they can offer contain the truth for as few as 25% of new models. Two checkpoints of one family compared on a shared sample of 40 cells must differ by about 0.028 to be told apart; 120 cells bring this to 0.010. Leaving out the three largest cells cuts compute to 9.4% of all variants at 40 cells with a bias of at most 0.0041. Code, sampling panels and all results are released.

  **Keywords:** protein fitness prediction; deep mutational scanning; ProteinGym; benchmark subsampling; survey sampling; model evaluation.
---

# Introduction

Deep mutational scanning (DMS) measures the effect of thousands of mutations of one protein in a single experiment [@fowler2014deep]. Collections of such experiments became the standard test for models that predict mutation effects without supervision [@hopf2017mutation; @riesselman2018deep]: 34 data sets on 21 proteins and a tRNA gene in 2017 [@hopf2017mutation], 41 scans in 2021 [@meier2021language], and 217 substitution assays with 2.47 million variants in ProteinGym [@notin2023proteingym], whose leaderboard now lists 97 zero-shot models. A model's place on that leaderboard is decided by one number, the average Spearman correlation aggregated over assays by a fixed rule.

Computing that number is cheap for a small protein language model and expensive for models that need an alignment, a structure or a long autoregressive pass for every protein, and for anything evaluated through a paid interface. During development the cost is multiplied by every checkpoint and ablation. Evaluating on a subset is therefore common. The 41 scans used to evaluate ESM-1v were split into a validation set of ten and a test set of the rest [@meier2021language]. Tranception used 10 of its 87 substitution assays as a validation set for architecture decisions [@notin2022tranception]. A 2026 fitness-prediction harness validates on 21 ProteinGym assays with distinct UniProt identifiers [@tan2026harness]. A 2026 benchmark of general-purpose language models scores 50 sampled variants per assay [@arora2026pgllm].

None of these subsets comes with a statement of how close its number is to the official score, and the question has not been studied for ProteinGym. Recent analyses ask a different question: how certain the full leaderboard is. ProteinGym reports, for every model, a bootstrap standard error of its difference to the best model [@notin2023proteingym]. A technical note by Dutta derives rank intervals and the smallest detectable gain for the same leaderboard [@dutta2026proteingym]. Trivedi and colleagues examine how the supervised leaderboard moves with the cross-validation split and the aggregation rule [@trivedi2026split], and Wang and Kollasch show that leaderboard rank says little about which model to trust for optimisation [@wang2026good]. All of them take the full benchmark as given.

Evaluating on part of a benchmark has been studied for language models. Perlitz and colleagues showed that rankings on HELM survive heavy subsampling [@perlitz2024efficient]. Anchor-point methods [@vivek2024anchor] and tinyBenchmarks [@maiapolo2024tinybenchmarks] go further and learn, from models already evaluated, a small fixed set of examples from which the full score can be predicted. Survey statistics offers a different route with a century of theory behind it: draw the subset at random by a known design, and the error of the estimate follows from the design alone, whatever the model being evaluated [@cochran1977sampling; @sarndal1992model; @neyman1934two]. Auxiliary information, here the published scores of earlier models, can then be used to shrink that error without giving up the guarantee [@sarndal1992model], an idea that has recently re-entered machine learning as prediction-powered inference [@angelopoulos2023prediction] and as a framework for efficient evaluation in computer vision [@fogliato2024framework].

This paper brings the two routes to ProteinGym and compares them on the same footing. Its contributions are as follows.

1. It writes the official ProteinGym score as a stratified population mean with very unequal weights per assay, and shows what this implies for subsets drawn in the usual way.
2. It measures, for every one of 96 leaderboard models treated as new, the error of random-sample estimators with and without auxiliary information, and verifies that their confidence intervals hold.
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

The analysis uses the ProteinGym repository at commit `144fe22` of 24 March 2026, which holds the tables of release v1.3 [@notin2023proteingym]. For the zero-shot substitution benchmark the repository holds one table per metric with the score of every model on every assay, for Spearman correlation, AUC, MCC, NDCG and top-K recall, together with an assay reference file that gives the number of variants, the source study and the function type of each assay. The Spearman table lists 97 models on 217 assays of 186 proteins. One model, Protriever, has no score on 17 assays and is left out, since its official score is computed on a different set of assays. The remaining 96 models span 2017 to 2025 (2017: 2, 2018: 2, 2019: 4, 2021: 9, 2022: 21, 2023: 23, 2024: 20, 2025: 15).

The type of each model (single sequence, alignment-based, structure-aware and their combinations) is taken from the leaderboard, and its year from the reference the leaderboard cites; three models whose reference carries no year were dated by hand (Appendix C). Models are grouped into 37 families, where a family collects checkpoints that differ only in size, ensembling or one hyper-parameter, such as the six ESM-2 sizes. Of these, 20 have more than one member. For the regression estimator, models are also placed in three classes: 32 structure-aware, 19 alignment-based without structure, and 45 single-sequence.

As a check on the reading of the aggregation rule, the official score of every model was recomputed from the per-assay table. All 96 of 96 agree with the leaderboard to the three decimals it prints, for each of the five metrics (Table 9).

# Methods

## The target

Call a pair of UniProt identifier and function type a *cell*. There are $N = 200$ cells; 12 of them hold more than one assay, at most 4. Cells fall into $H = 5$ strata by function type, with $N_h$ cells in stratum $h$. For a given model let $y_u$ be the mean of its per-assay metric over the assays of cell $u$. The official score is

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

*Difference.* Let $x_u$ be the consensus score of cell $u$, the mean over reference models of their score on that cell, which is public for all 200 cells. Then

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

- *Unseen family.* All models outside the target's family (86 to 95 models). All 96 models serve as targets. This removes near-duplicates of the target and is the main setting.
- *Earlier years only.* All models whose year precedes the target's. Targets are the 79 models of 2022 to 2025; they have 17 to 81 reference models.
- *New model class.* Targets are the 32 structure-aware models; the reference set is the 64 models that use no structure. This mimics the arrival of a class of model that behaves differently across function types.

## Measures

For each target model and budget, random-sample estimators are evaluated over 4,000 independent samples (2,000 in the comparison across reference sets); for the weighted mean and the difference estimator the exact design variance is also computed, and agrees. Reported are the bias, the root-mean-square error (RMSE) over samples and models, the share of nominal 95% intervals that contain $\theta$, and the rank error: the absolute difference between the leaderboard rank implied by the estimate and the true rank, both taken among the other 95 models. A fixed subset yields one error per model; its RMSE is taken over models.

## Two models on one subset

When two models $A$ and $B$ are scored on the same stratified sample, the estimate of $\theta_A - \theta_B$ is the weighted mean of the per-cell differences, and its variance follows from the same formula applied to $y_A - y_B$. This is the paired analysis recommended for model evaluations in general [@miller2024adding]. For all 4,560 pairs of models the standard error of this estimate is computed for equal allocation, together with the probability that the subset orders the pair as the full benchmark does and the smallest difference detectable with 80% power at the two-sided 5% level, 2.8 standard errors. The normal approximation behind the ordering probability was checked by simulation on 300 random pairs (mean absolute deviation 0.0023).

## Compute cost

Cost is counted in variants to be scored. A cell that is very expensive can be left out of the sampling frame and its score predicted by the same expression the difference estimator uses, the consensus plus the mean sample residual of its stratum. The estimator is then no longer design-unbiased; its bias equals the stratum weight times the left-out share of the stratum times the difference between the mean residual of sampled and left-out cells (Appendix A), and is reported as realised for every model. The variance estimate receives an allowance for the predicted cells.

## The benchmark's own sampling error

If the cells of the benchmark are themselves regarded as a sample of the proteins that could have been assayed, the full-benchmark score has standard error $\mathrm{SE}_{\mathrm{full}} = (\sum_h W_h^2 S_h^2 / N_h)^{1/2}$. A subset adds its subsampling variance, so the total standard error is inflated by the factor $(1 + \mathrm{Var}_{\mathrm{sub}}/\mathrm{SE}_{\mathrm{full}}^2)^{1/2}$. This factor is used to judge when a subset is large enough.

## Software

The analysis is written in Python with NumPy [@harris2020array], pandas [@mckinney2010data], SciPy [@virtanen2020scipy] and scikit-learn [@pedregosa2011scikit], and the figures are drawn with Matplotlib [@hunter2007matplotlib]; the versions used are listed in the repository. The released package contains the pinned input tables, a test suite that includes full enumeration of all samples of a small population to confirm unbiasedness and the variance formulas, and scripts that regenerate every table, figure and number in this paper; the numbers in the text are filled in from the results files by script.

# Results

## The official score weights assays very unequally

Table 1 and Figure 1 show the five function types. Because each type carries one fifth of the score, a binding cell weighs 0.0167 and a stability cell 0.0030, a ratio of 5.5. If all cells were equally variable, the 200 cells would therefore be worth about 128 equally weighted ones (Kish's effective sample size [@kish1965survey]). Stability holds 33% of the cells and 5.5% of the variants; binding holds 6% of the cells and 30.5% of the variants. Sixty-four of the 66 stability assays come from one study [@tsuboyama2023mega].

Compute is more concentrated still. The median cell has 2,307 variants. The largest, which holds the two assays of protein G domain B1 (the larger one from Olson and colleagues [@olson2014comprehensive]), has 686,322, which is 27.8% of the benchmark. The three largest cells (SPG1_STRSG, HIS7_YEAST, PHOT_CHLRE) hold 54.7% of all variants and the ten largest 66.3%.

| Function type | Cells | Assays | Variants | Share of variants | Weight of one cell | Share of cells |
| :-------------------- | -------: | --------: | -----------: | -----------: | -----------: | ---------: |
| Activity | 40 | 43 | 447,319 | 18.1% | 0.0050 | 20% |
| Binding | 12 | 13 | 751,063 | 30.5% | 0.0167 | 6% |
| Expression | 18 | 18 | 97,869 | 4.0% | 0.0111 | 9% |
| Organismal fitness | 64 | 77 | 1,034,722 | 42.0% | 0.0031 | 32% |
| Stability | 66 | 66 | 134,794 | 5.5% | 0.0030 | 33% |
| **All** | 200 | 217 | 2,465,767 | 100% |  | 100% |

Table: The benchmark by function type. A cell is a pair of protein and function type; every function type carries one fifth of the official score.

![Share of cells and of variants by function type. Each type carries 20% of the score, so cells of small types weigh more, and the types that cost most to score are not the ones that hold most cells.](figures/fig1_structure.png){width=88%}

## Subsets as they are usually drawn

A plain average over assays does not estimate the official score even when all 217 assays are used: it is higher by 0.015 on average over models, higher for 84 of 96 models, and off by between −0.020 and +0.038 (the largest for ProteinMPNN). The many stability and organismal-fitness assays dominate the plain average, and models differ in how well they do on them. A random subset inherits this bias and adds noise (Table 2): at 40 assays the RMSE is 0.031, at 150 assays it is still 0.020, and it cannot fall below 0.019, the root-mean-square of the bias over models.

Applying the nested rule to a random subset removes most of the bias but not the noise, and small subsets often miss a function type altogether: 79% of 10-assay subsets, 40% of 20-assay subsets and 10% of 40-assay subsets lack at least one of the five types, usually binding or expression, and the average is then taken over the types that remain.

Stratifying by function type fixes both problems. Allocation matters: equal allocation has 20% less variance than proportional allocation at 40 cells and 45% less at 80, because proportional allocation gives the small, heavily weighted types too few cells. The allocation planned from reference models is close to equal (Appendix B).

| Subset and estimator | n = 10 | n = 20 | n = 40 | n = 80 |
| :---- | ----: | ----: | ----: | ----: |
| Random assays, plain average | 0.058 | 0.042 | 0.031 | 0.024 |
| Random assays, nested average | 0.063 | 0.046 | 0.033 | 0.020 |
| Stratified, proportional; weighted mean | 0.050 | 0.035 | 0.024 | 0.016 |
| Stratified, equal; weighted mean | 0.050 | 0.034 | 0.022 | 0.012 |
| Stratified, planned; difference estimator | 0.032 | 0.022 | 0.014 | 0.008 |
| Stratified, planned; regression estimator | 0.057 | 0.022 | 0.013 | 0.007 |

Table: Root-mean-square error of the estimated official score (Spearman) over 96 models, by how the subset is drawn and analysed. $n$ is the number of assays for the first two rows and of cells for the others.

## Designed samples and auxiliary information

The scores of other models explain a large part of what a new model does on a cell: across budgets the difference estimator has 54% to 59% less variance than the weighted mean on the same samples (Table 3, Figure 2a). At 40 cells its RMSE is 0.014, against 0.022 for the weighted mean and 0.031 for 40 random assays averaged plainly, a 4.8-fold difference in mean squared error. A designed sample of 20 cells analysed this way (0.022) is as accurate as a plain average of 80 random assays (0.024).

The regression estimator needs enough cells to fit its coefficients. Below 20 cells it is worse than the difference estimator; at 20 the two are equal; at 40 it has 17% less variance and at 80, 22% less. The weighted mean and the difference estimator are unbiased in theory, and the simulation agrees: over 1,920 combinations of model, budget and estimator the largest simulated bias is 0.0026, and 4.3% of the standardised biases exceed 1.96 in absolute value, as chance alone would give. The bias of the regression estimator is at most 0.0017 from 40 cells on.

| Cells | Estimator | RMSE | Mean 95% half-width | Coverage | Lowest coverage, one model | Mean rank error |
| ------: | :--------------- | --------: | ------------: | ----------: | --------------: | ----------: |
| 20 | Weighted mean | 0.034 | ±0.071 | 94.9% | 93.7% | 10.8 |
| 20 | Difference | 0.022 | ±0.044 | 94.2% | 90.1% | 6.4 |
| 20 | Regression | 0.022 | ±0.040 | 92.0% | 87.3% | 6.3 |
| 40 | Weighted mean | 0.022 | ±0.044 | 95.0% | 94.1% | 7.0 |
| 40 | Difference | 0.014 | ±0.027 | 94.6% | 92.3% | 4.2 |
| 40 | Regression | 0.013 | ±0.024 | 94.0% | 91.0% | 3.8 |
| 80 | Weighted mean | 0.012 | ±0.023 | 95.0% | 94.3% | 3.8 |
| 80 | Difference | 0.008 | ±0.015 | 94.7% | 93.2% | 2.4 |
| 80 | Regression | 0.007 | ±0.013 | 94.5% | 93.1% | 2.1 |
| 120 | Weighted mean | 0.007 | ±0.014 | 94.9% | 94.1% | 2.3 |
| 120 | Difference | 0.005 | ±0.009 | 94.8% | 93.8% | 1.5 |
| 120 | Regression | 0.004 | ±0.008 | 94.7% | 93.1% | 1.3 |

Table: Random-sample estimators with unseen-family reference models: error, mean half-width of the 95% interval, share of intervals that contain the official score (overall and for the worst model), and mean absolute error in leaderboard rank. 4,000 samples per model and budget.

In terms of budget, a 95% half-width of 0.03 needs about 80 cells with the weighted mean and 40 with either assisted estimator; 0.02 needs 100, 80 and 60; and 0.01 needs 150, 120 and 120 of the 200 cells (Table 4). Rank is recovered only roughly from small samples: with 40 cells the rank implied by the difference estimator is off by 4.2 places on average, and with 80 cells the regression estimator's is off by 2.1, which is unsurprising when neighbours on the leaderboard differ by 0.0017 at the median.

| Target 95% half-width | Weighted mean | Difference | Regression |
| :---- | ----: | ----: | ----: |
| ±0.05 | 40 | 20 | 20 |
| ±0.03 | 80 | 40 | 40 |
| ±0.02 | 100 | 80 | 60 |
| ±0.01 | 150 | 120 | 120 |

Table: Smallest number of cells, on the grid 10, 15, 20, 30, 40, 60, 80, 100, 120, 150, at which 1.96 times the RMSE falls below the target half-width.

How precise is precise enough? The full benchmark, regarded as a sample of proteins, has a standard error of 0.014 for the median model (0.008 to 0.018). A 40-cell sample with the difference estimator inflates this by 35%, an 80-cell sample by 12% and a 120-cell sample by 5%; the inflation drops below 25% at 55 cells and below 10% at 90. Beyond roughly that size a subset is limited less by what was left out than by the benchmark itself.

![(a) Error of the estimated official score against the number of cells scored, over 96 models. The upper horizontal line is the median sampling error of the full benchmark, the lower one the median gap between neighbours on the leaderboard. (b) Share of nominal 95% intervals that contain the official score.](figures/fig2_error_coverage.png){width=100%}

## The intervals hold

Coverage of the nominal 95% interval is 94.7% to 95.0% for the weighted mean and 93.8% to 94.8% for the difference estimator across all budgets (Figure 2b). For the regression estimator it is 92.0% at 20 cells, 94.0% at 40 and 94.5% at 80; without the leverage correction it would be lower. Coverage for the least favourable single model is 92.3% for the difference estimator and 91.0% for the regression estimator at 40 cells. The same holds when only earlier models serve as reference (Appendix B) and for a new model class (next section). The practical rule that follows is to use the difference estimator below 40 cells and the regression estimator from 40 cells on.

## Learned fixed subsets: more accurate for familiar models, unreliable for new ones

Table 5 compares the three fixed-subset methods with the random-sample estimators. When the reference set lacks only the target's own family, the learned subsets are the more accurate on average. At 40 cells their RMSE is 0.008 (proxy), 0.009 (factor model) and 0.011 (anchors) against 0.013 for the regression estimator, an advantage of up to 37%. At 80 cells the methods are level.

The advantage shrinks when only earlier models are available. For the same 79 target models, moving from the unseen-family to the earlier-years reference set changes the proxy's RMSE by +63% at 20 cells, +57% at 40 and +52% at 80, and the regression estimator's by +6%, +8% and +8%. At 40 cells the three fixed subsets remain somewhat ahead (0.010 to 0.012 against 0.014); at 80 cells the proxy is behind (0.010 against 0.008). Single models are missed by much more than the average suggests: the largest error of the proxy is 0.077 at 20 cells and 0.059 at 40.

| Reference set | Models | Cells | Anchors | Factor model | Proxy | Random: difference | Random: regression | Anchors, mean error | Factor, mean error | Proxy, mean error |
| :----------------- | -------: | ------: | --------: | --------: | --------: | ----------: | ----------: | ---------: | ---------: | ---------: |
| Unseen family | 96 | 20 | 0.014 | 0.015 | 0.013 | 0.022 | 0.022 | 0.000 | +0.002 | +0.002 |
| Unseen family | 96 | 40 | 0.011 | 0.009 | 0.008 | 0.014 | 0.013 | 0.000 | +0.001 | +0.001 |
| Unseen family | 96 | 80 | 0.006 | 0.006 | 0.007 | 0.008 | 0.007 | +0.001 | +0.001 | 0.000 |
| Earlier years only | 79 | 20 | 0.019 | 0.015 | 0.021 | 0.023 | 0.023 | −0.006 | −0.002 | −0.005 |
| Earlier years only | 79 | 40 | 0.012 | 0.010 | 0.012 | 0.015 | 0.014 | −0.001 | +0.003 | −0.001 |
| Earlier years only | 79 | 80 | 0.007 | 0.008 | 0.010 | 0.008 | 0.008 | +0.002 | +0.005 | −0.003 |
| New model class | 32 | 20 | 0.009 | 0.012 | 0.019 | 0.021 | 0.021 | +0.001 | +0.005 | 0.000 |
| New model class | 32 | 40 | 0.024 | 0.017 | 0.015 | 0.014 | 0.013 | −0.020 | −0.013 | −0.006 |
| New model class | 32 | 80 | 0.006 | 0.005 | 0.007 | 0.008 | 0.007 | −0.003 | +0.003 | +0.003 |

Table: Root-mean-square error over target models for three fixed subsets learned from reference models and for two random-sample estimators, and the mean signed error of the fixed subsets. Random-sample estimators have no systematic error by construction.

For a new model class the fixed subsets behave erratically (Figure 3). Learned from the 64 models that use no structure and applied to the 32 structure-aware models, the weighted anchors underestimate the official score at 19 of 20 subset sizes, by 0.040 on average at 10 cells, 0.031 at 25 and 0.020 at 40. An error of 0.02 is the distance between the third and the seventh model on the current leaderboard (0.507 and 0.485). The factor model errs in the same direction by less (0.021 at 10 cells, 0.013 at 40). Error does not fall steadily with size: adding five cells increased the RMSE in 7 of 19 steps for the anchors, 7 for the factor model and 4 for the proxy, for example from 0.009 at 20 cells to 0.037 at 25 for the anchors. The error of the random-sample estimators falls at every step, by construction.

This does not make the fixed subsets inaccurate on average in this setting. The factor model has a lower RMSE than the difference estimator at 17 of the 20 sizes and the proxy at 14. What they lack is a way to know when they are wrong (Table 6). The proxy's leave-one-model-out error at 40 cells is 0.0025; its actual error on an unseen family is 0.008, 3.2 times larger. Holding out whole families during calibration barely helps (0.0028), most likely because the subset itself was selected on all reference models. An interval of 1.96 such errors contains the truth for 25% to 62% of models across settings and sizes. The anchors and the factor model are roughly calibrated for familiar models (91% and 94% at 40 cells) and fail for a new class at some sizes and not others (100% and 97% at 20 cells, 44% and 66% at 40). The random-sample intervals contain the truth for 94.2% to 94.7% of samples (difference) and 91.9% to 94.7% (regression) in every setting.

| Reference set | Cells | Anchors | Factor model | Proxy | Random: difference | Random: regression |
| :-------------------- | -------: | ---------: | ----------: | ---------: | -----------: | -----------: |
| Unseen family | 20 | 92% | 91% | 62% | 94.2% | 91.9% |
| Unseen family | 40 | 91% | 94% | 56% | 94.6% | 94.1% |
| Unseen family | 80 | 91% | 92% | 50% | 94.7% | 94.5% |
| Earlier years only | 20 | 86% | 90% | 48% | 94.3% | 92.5% |
| Earlier years only | 40 | 89% | 92% | 62% | 94.4% | 94.2% |
| Earlier years only | 80 | 81% | 82% | 52% | 94.7% | 94.5% |
| New model class | 20 | 100% | 97% | 25% | 94.5% | 93.3% |
| New model class | 40 | 44% | 66% | 44% | 94.6% | 94.5% |
| New model class | 80 | 88% | 94% | 38% | 94.7% | 94.7% |

Table: Share of cases in which a nominal 95% error bar contains the official score. For fixed subsets the error bar is 1.96 times the method's error on reference models (in sample for anchors; cross-validated with whole families held out for the factor model and the proxy) and the share is over target models. For random samples it is the share of samples, averaged over models.

![Fixed subsets learned from the 64 models that use no structure, applied to the 32 structure-aware models. (a) Mean signed error. (b) Root-mean-square error; the grey curve is the difference estimator on a random sample of the same size.](figures/fig3_fixed_subsets.png){width=100%}

## Comparing two models on a shared subset

Ablations compare two models on the same subset, and the comparison is more precise than either score because cell difficulty cancels. Table 7 gives the precision for all pairs of leaderboard models, for the 166 pairs within a family, which stand in for checkpoints of one project, and for the 95 pairs of neighbours on the leaderboard.

For two models of one family, the standard error of the difference is 0.0152 on 20 cells, 0.0099 on 40, 0.0057 on 80 and 0.0035 on 120. The smallest difference detectable with 80% power is therefore 0.043, 0.028, 0.016 and 0.010. Members of a family differ by 0.022 at the median (interquartile range 0.008 to 0.060), so a 40-cell subset separates 66% of such pairs at the 95% level and orders 93% of them correctly. Differences of 0.005 to 0.01 are below what even 80 cells can detect.

Neighbours on the leaderboard cannot be separated by any subset: with 120 cells 68% are ordered correctly, where a coin gives 50%. This is not a weakness of subsets alone. With all 200 cells and the benchmark's own sampling error, only 6% of neighbouring pairs differ significantly, in line with Dutta's finding for the top of the leaderboard [@dutta2026proteingym].

| Pairs of models | Pairs | Cells | Median SE of the difference | Median detectable difference | Ordered correctly | Separated at 95% |
| :------------------------ | -------: | -------: | -------------: | -------------: | ----------: | ----------: |
| All pairs | 4560 | 20 | 0.0295 | 0.083 | 91.4% | 56% |
| All pairs | 4560 | 40 | 0.0192 | 0.054 | 94.5% | 73% |
| All pairs | 4560 | 80 | 0.0109 | 0.030 | 97.0% | 85% |
| All pairs | 4560 | 120 | 0.0065 | 0.018 | 98.2% | 91% |
| Same family | 166 | 20 | 0.0152 | 0.043 | 89.1% | 49% |
| Same family | 166 | 40 | 0.0099 | 0.028 | 92.9% | 66% |
| Same family | 166 | 80 | 0.0057 | 0.016 | 96.3% | 79% |
| Same family | 166 | 120 | 0.0035 | 0.010 | 97.9% | 90% |
| Adjacent on leaderboard | 95 | 20 | 0.0258 | 0.072 | 56.9% | 2% |
| Adjacent on leaderboard | 95 | 40 | 0.0167 | 0.047 | 59.3% | 5% |
| Adjacent on leaderboard | 95 | 80 | 0.0098 | 0.027 | 63.6% | 6% |
| Adjacent on leaderboard | 95 | 120 | 0.0060 | 0.017 | 68.2% | 12% |

Table: Two models scored on one stratified sample with equal allocation. Standard error of the estimated difference of official scores, smallest difference detectable with 80% power at the 5% level, share of pairs the subset orders as the full benchmark does, and share whose true difference exceeds 1.96 standard errors.

![Probability that a shared stratified sample orders two models as the full benchmark does, against their true difference, for all 4,560 pairs of leaderboard models.](figures/fig4_pairs.png){width=88%}

## Compute cost

A stratified sample of 40 cells is 20% of the cells but 29.6% of the variants in expectation, because binding cells are both heavily sampled and large (Table 8, Figure 5). Leaving the single largest cell out of the frame and predicting it brings the expected cost to 13.5%; leaving out the three largest brings it to 9.4%, a 3.1-fold saving, with no change in RMSE (0.014). The price is a bias that sampling cannot detect: over the 96 models its root mean square is 0.0018 and its largest value 0.0041, small beside the sampling error at these sizes, and coverage stays at 94.5%. Leaving out ten cells saves little more (7.5%); the bias then reaches 0.0102 for one model, and coverage for the worst-affected model falls to 75.4% at 80 cells. Three to five cells is a sensible limit.

| Cells left out | Their share of all variants | Cells sampled | Expected share of variants scored | RMSE | RMS bias over models | Largest bias, one model | Coverage | Lowest coverage, one model |
| --------: | ----------: | --------: | -----------: | -------: | ---------: | ---------: | ---------: | ----------: |
| 0 | 0.0% | 40 | 29.6% | 0.014 | 0.0002 | 0.0007 | 94.5% | 92.5% |
| 0 | 0.0% | 80 | 54.9% | 0.008 | 0.0001 | 0.0003 | 94.7% | 93.5% |
| 1 | 27.8% | 40 | 13.5% | 0.014 | 0.0018 | 0.0048 | 94.4% | 92.2% |
| 1 | 27.8% | 80 | 27.3% | 0.008 | 0.0018 | 0.0051 | 94.4% | 89.8% |
| 3 | 54.7% | 40 | 9.4% | 0.014 | 0.0018 | 0.0041 | 94.5% | 92.2% |
| 3 | 54.7% | 80 | 18.8% | 0.008 | 0.0018 | 0.0039 | 94.6% | 89.7% |
| 5 | 59.4% | 40 | 8.7% | 0.014 | 0.0023 | 0.0055 | 94.3% | 90.8% |
| 5 | 59.4% | 80 | 17.3% | 0.008 | 0.0023 | 0.0055 | 94.2% | 86.6% |
| 10 | 66.3% | 40 | 7.5% | 0.014 | 0.0035 | 0.0102 | 93.8% | 88.8% |
| 10 | 66.3% | 80 | 14.7% | 0.008 | 0.0035 | 0.0103 | 93.4% | 75.4% |

Table: Cost and accuracy of the difference estimator when the most expensive cells are never scored but predicted. Bias is the mean error over samples for each model; its root mean square and maximum are over the 96 models.

![Root-mean-square error against the expected share of all variants that must be scored, for samples of 20, 40 and 80 cells, when the costliest cells are left out and predicted.](figures/fig5_cost.png){width=88%}

## Other metrics

The same analysis for ProteinGym's other four metrics gives the same picture (Table 9). The consensus of other models removes 58% to 61% of the subsampling variance for Spearman, AUC, MCC and top-K recall, and 83% for NDCG. Relative to the spread of scores across models, 40 cells give an error of 0.18 standard deviations for Spearman and 0.31 for top-K recall, the metric on which models are packed most closely.

| Metric | Official scores reproduced | SD of scores across models | Sampling error of the full benchmark | RMSE at 40 cells: weighted mean | RMSE at 40 cells: difference | Variance removed by the consensus | RMSE (difference) / SD across models |
| :---------- | ----------: | ---------: | ----------: | ----------: | ----------: | ----------: | ----------: |
| Spearman | 96/96 | 0.079 | 0.0140 | 0.0216 | 0.0141 | 58% | 0.18 |
| AUC | 96/96 | 0.043 | 0.0076 | 0.0123 | 0.0078 | 60% | 0.18 |
| MCC | 96/96 | 0.063 | 0.0115 | 0.0185 | 0.0115 | 61% | 0.18 |
| NDCG | 96/96 | 0.033 | 0.0136 | 0.0187 | 0.0078 | 83% | 0.24 |
| Top-K recall | 96/96 | 0.025 | 0.0076 | 0.0124 | 0.0078 | 60% | 0.31 |

Table: The five ProteinGym metrics. All official scores are reproduced; errors are in the units of each metric.

# Recommendations

For anyone who evaluates on part of ProteinGym, the results suggest the following.

1. Do not average random assays. Sample cells within function types with about the same number from each, and combine the stratum means with the benchmark's own weights.
2. Use the published per-assay scores of other models as auxiliary information: the difference estimator below 40 cells, the regression estimator on class-wise consensus scores from 40 cells on. Report the interval with the estimate.
3. Choose the budget from Table 4. Past about 90 cells the subset adds less than 10% to the uncertainty the full benchmark already has.
4. Compare checkpoints on the same sample and report the paired difference with its standard error. On 40 cells, a difference under about 0.028 between related models is not evidence of anything.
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

The ProteinGym score is a weighted mean over a finite population of protein-function cells, and classical sampling theory applies to it directly. A stratified random sample of a fifth of the cells, read through the scores that earlier models obtained on the same cells, recovers the official score to about 0.014, with an interval that keeps its coverage even for a class of model absent from the reference set, at a tenth of the compute once three very large cells are set aside. Learned fixed subsets can be more accurate for models like those they were learned from, but they cannot tell when a model is not like those. For day-to-day development the most useful number may be the least flattering one: on 40 cells, two related checkpoints must differ by nearly 0.03 before the subset can tell them apart.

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

| Cells | Allocation | RMSE of the weighted mean | Cells per function type |
| ----: | :---- | ----: | :---- |
| 20 | proportional | 0.035 | 4 3 3 5 5 |
| 20 | equal | 0.034 | 4 4 4 4 4 |
| 20 | neyman | 0.034 | 4 4 4 4 4 |
| 40 | proportional | 0.024 | 8 4 5 11 12 |
| 40 | equal | 0.022 | 8 8 8 8 8 |
| 40 | neyman | 0.022 | 8 8 7 8 9 |
| 80 | proportional | 0.016 | 16 6 8 25 25 |
| 80 | equal | 0.012 | 17 12 17 17 17 |
| 80 | neyman | 0.012 | 18 12 15 17 18 |

Table: Allocations and the exact RMSE of the weighted mean. The planned allocation here minimises the forecast variance of the weighted mean; function types are in the order activity, binding, expression, organismal fitness, stability.

| Cells | RMSE: mean | RMSE: difference | RMSE: regression | Coverage: mean | Coverage: difference | Coverage: regression |
| ------: | ---------: | ----------: | ----------: | ----------: | ----------: | ----------: |
| 20 | 0.034 | 0.023 | 0.023 | 94.8% | 94.2% | 92.5% |
| 40 | 0.022 | 0.015 | 0.014 | 94.8% | 94.5% | 94.2% |
| 80 | 0.012 | 0.008 | 0.008 | 94.9% | 94.7% | 94.5% |

Table: Random-sample estimators for the 79 models of 2022 to 2025 when only models of earlier years serve as reference.

| Cells | RMSE: difference | RMSE: regression, consensus | RMSE: regression, class-wise | RMSE: regression, components | Coverage: difference | Coverage: consensus | Coverage: class-wise | Coverage: components |
| ------: | ----------: | ----------: | ----------: | -----------: | ----------: | ----------: | ----------: | -----------: |
| 20 | 0.022 | 0.022 | 0.022 | 0.021 | 94.2% | 93.7% | 92.0% | 90.4% |
| 40 | 0.014 | 0.014 | 0.013 | 0.012 | 94.6% | 94.4% | 94.0% | 93.8% |
| 80 | 0.008 | 0.008 | 0.007 | 0.006 | 94.7% | 94.7% | 94.5% | 94.5% |
| 120 | 0.005 | 0.005 | 0.004 | 0.004 | 94.8% | 94.8% | 94.7% | 94.6% |

Table: Choice of auxiliary variables for the regression estimator (unseen-family reference models): the consensus alone, the three class-wise consensus scores used in the main text, and the consensus plus three principal components of the reference models' cell scores, centred within function type.

# Appendix C. Models {-}

Years were set by hand for PoET (2023, the leaderboard reference links the NeurIPS 2023 proceedings) and for the two ESM C checkpoints (2024, the year of the ESM Cambrian release). The table lists the 37 families of the 96 models analysed.

| Family | Models | Type on the leaderboard | Year |
| :---- | ----: | :---- | :---- |
| ProtSSN | 10 | Single sequence & Structure | 2023 |
| xTrimoPGLM | 7 | Single sequence | 2025 |
| Tranception | 6 | Single sequence | 2022 |
| ESM2 | 6 | Single sequence | 2023 |
| ProSST | 6 | Single sequence & Structure | 2024 |
| Progen3 | 6 | Single sequence | 2025 |
| Progen2 | 5 | Single sequence | 2022 |
| RITA | 4 | Single sequence | 2022 |
| CARP | 4 | Single sequence | 2023 |
| S2F/S3F | 4 | Single sequence & Structure | 2024 |
| TranceptEVE | 3 | MSA | 2022 |
| DeepSequence | 2 | MSA | 2018 |
| Unirep | 2 | Single sequence | 2019 |
| ESM-1v | 2 | Single sequence | 2021 |
| EVE | 2 | MSA | 2021 |
| MSA Transformer | 2 | MSA | 2021 |
| VESPA | 2 | Single sequence | 2021 |
| MIF | 2 | Structure | 2023 |
| ESM-C | 2 | Single sequence | 2024 |
| SaProt | 2 | Single sequence & Structure | 2024 |
| EVmutation | 1 | MSA | 2017 |
| Site-Independent | 1 | MSA | 2017 |
| ESM-1b | 1 | Single sequence | 2019 |
| GEMME | 1 | MSA | 2019 |
| Wavenet | 1 | MSA | 2021 |
| ESM-IF1 | 1 | Structure | 2022 |
| ProtGPT2 | 1 | Single sequence | 2022 |
| ProteinMPNN | 1 | Structure | 2022 |
| PoET (200M) | 1 | MSA | 2023 |
| AIDO Protein-RAG | 1 | Structure & MSA | 2024 |
| ESCOTT | 1 | Structure & MSA | 2024 |
| MULAN | 1 | Single sequence & Structure | 2024 |
| SiteRM | 1 | MSA | 2024 |
| VenusREM | 1 | Structure & MSA | 2024 |
| VespaG | 1 | Single sequence | 2024 |
| ESM3 open (1.4B) | 1 | Single sequence, Structure & Function annotations | 2025 |
| RSALOR | 1 | Structure & MSA | 2025 |

Table: Model families.
