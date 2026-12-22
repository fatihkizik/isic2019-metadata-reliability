# Study design and data guide

The study used 23,243 eligible images from the ISIC 2019 training release. The approved split comprised 13,942 training, 3,490 validation, 2,318 calibration and 3,493 test images. Grouping connected images that shared lesion identifiers, eligible byte duplicates and unresolved near-duplicate pairs. This design cannot establish patient-level independence.

The study selected frozen-feature heads by validation performance, then fitted calibration on the calibration partition. The core protocol was fixed before test scoring. Explanation, timing and subgroup settings were locked after core scoring and before those analyses. This package contains cohort statistics from the Google Colab evaluation and the subsequent analyses of archived predictions. It cannot check individual assignments or the underlying checkpoints.

## Primary and post hoc comparisons

I denotes the image-only model. F combines dermoscopic features with clinical metadata. M uses fusion with random training-time masking. D uses only clinical fields. M50 uses a fixed 50% training mask rate. The clinical fields were age, recorded sex and anatomical site. Training-time masking differs from field removal during evaluation.

The primary comparison uses mixture-temperature calibration and a 50% random probability of removal per field. The 3,142 complete cases comprise 1,493 conservative groups. Brier score is the mean sum of squared differences from the eight-class one-hot label. The original fixed-coverage evaluation retained the 2,514 most confident cases per replicate. Ties used original image order. A lower score or error is preferable.

The post hoc analyses compare I with F and M at 25% and 50% removal and repeat the primary comparison after excluding groups exposed to an earlier pilot. There were 140 direct pilot overlaps in 51 groups. Excluding every test member of those groups removed 160 images. This left 3,333 images overall and 2,986 complete cases, with 2,389 retained per replicate. Exclusion does not undo the original pilot exposure.

- [Replicate endpoints](../data/matched/replicate_endpoints.csv) contain 120 cohort statistics. Mask identifiers index experimental replicates. They do not specify which cases lost a field. The workflow compares 90 original-cohort rows against the [core metric grid](../data/core_metrics.csv).
- Average five mask results per model and seed. Take the first model minus the second within seed, then average the three differences. Report the sample standard deviation across seeds separately. Multiply retained-error proportions by 100 to obtain percentages and express differences in percentage points.
- The original class-stratified paired lesion-group bootstrap used 2,000 draws. For each endpoint the [interval inputs](../data/matched/interval_edges.csv) contain only sorted ranks 50, 51, 1950 and 1951, indexed from one. Linear interpolation gives the lower limit from 0.025 × rank 50 + 0.975 × rank 51 and the upper limit from 0.975 × rank 1950 + 0.025 × rank 1951. The limits are conditional on the fitted models. This checks interpolation, without validating the underlying draw distribution. The retained rank values are rounded to 12 decimal places. Computed summaries are checked to an absolute tolerance of 1e-10.
- The [pilot cohort table](../data/matched/pilot_reconciliation.csv) supports subtraction of whole groups. Individual overlap identification, ordering and reranking cannot be reconstructed from these rows.

## Reporting guide

| Research question | What the code checks | Limits |
| --- | --- | --- |
| RQ1 · Classification | Mean balanced accuracy, macro F1 and area under the receiver operating characteristic curve for the full and complete cohorts. | The validation grid can be checked without individual labels or model files. |
| RQ2 · Missingness rate | Native-temperature Brier score, negative log likelihood, classification performance and standard deviations across seeds and masks. | Rates 0 and 1 have one deterministic mask. Mask dispersion is undefined there. |
| RQ3 · Field identity | Balanced accuracy for native input, random removal, withheld anatomical site and site-dependent removal of age. | Scenario intervals are archived references. Native and structured scenarios use the full cohort. |
| RQ4 · Calibration | Compare raw probabilities, native temperature and mixture temperature. Recompute mean replicate 15-bin expected calibration error (ECE) and pooled prediction counts. | A series pools 47,130 instances from 3,142 images. The graph combines the first four bins for display. Pooled 15-bin ECE is a reference value. |
| RQ5 · Review | Check [pooled totals](../data/review_totals.csv) for 45 model, seed and mask combinations. Compare fixed review with transferred calibration thresholds using maximum-probability and entropy rankings. | Coverage and risk are proportions here. Diagnosis-specific counts are withheld. |
| RQ6 · Explanations | Check sample sizes and interval ordering in archived controls and field ablation summaries. True-class Grad-CAM used 80 images, of which 72 had an observed site. | Constant maps made some comparisons undefined. Batch-one logits exceeded tolerance in the replay check while original-batch replays passed. Resets were limited to the head. The public data cannot regenerate the maps. |
| RQ7 · Runtime | Pool 1,800 saved Tesla T4 timings, compute median and 95th percentile in milliseconds, sum head-search time and check the training-only budget decision. | No fresh hardware measurement. Head search excludes shared feature generation. Fine-tuning was skipped, so its benefit was unmeasured. |

The Tesla T4 protocol used batch size one, ten warm-ups and 100 calls per model, seed and scope. The clock was a performance counter with GPU synchronization before and after each warmed call. Model-only timing used device-ready inputs and included the encoder and head. End-to-end timing added reading from local storage, integrity checking, decoding, resizing, normalization, metadata preparation, transfer, calibrated probabilities and confidence. Network and queueing time were excluded.

The [exploratory support summary](../data/summary/subgroup_support_summary.csv) gives counts of reported and suppressed strata per field and model. Missing values were explicit strata. The study required at least 30 images and 15 conservative groups. Balanced accuracy required all eight diagnoses. Limited intervals had fewer than 1,600 valid draws out of 2,000. The table contains no subgroup-specific performance estimates.

See the [reporting code](../analysis/reports.py), [plotting code](../analysis/plots.py) and [attribution notices](RIGHTS.md).
