# Reliability and Explainability in Multimodal Skin Lesion Classification

**Fatih Ridvan Kizik** · [Project citation](CITATION.cff) · [Reporting notebook](ISIC2019_public.ipynb) · [Study design and data guide](docs/EVIDENCE.md)

How does missing clinical context affect the reliability of a skin lesion classifier? This repository provides a CPU workflow for checking aggregate results from a retrospective eight-class study using the ISIC 2019 training collection. The study compared dermoscopic images alone with models that also used age, recorded sex and anatomical site.

The internal test partition contained 3,493 images. The primary analysis used 3,142 images with all three fields available before simulated removal. These findings concern this internal evaluation. Patient-level independence could not be verified.

## Primary comparison

Each observed field had a 50% probability of removal. Both fusion models used matched test cases, masks and training seeds. The comparison used mixture-temperature calibration. The last column gives masking-trained fusion minus standard fusion, with paired 95% lesion-group bootstrap intervals conditional on the fitted models.

| Endpoint | Standard fusion | Masking-trained fusion | Difference (95% interval) |
| --- | ---: | ---: | ---: |
| Multiclass Brier score | 0.5474 | 0.5512 | +0.0038 [0.0001, 0.0078] |
| Retained error at fixed 80% coverage | 35.85% | 35.95% | +0.10 percentage points [−0.52, 0.75] |

Standard fusion had a small Brier advantage. The retained-error comparison was inconclusive. Fixed coverage retained 2,514 cases per replicate. A transferred threshold allows coverage to vary and is reported separately.

The [matched comparisons](figures/Matched.pdf) also show the **post hoc** image-only comparisons and sensitivity analysis excluding pilot-overlap groups. At 50% removal, the image-only model had lower Brier scores than both fusion models. The image-only retained-error interval excluded zero against masking-trained fusion and crossed zero against standard fusion. These exploratory contrasts do not establish general superiority. See [paired estimates](data/matched/contrasts.csv), [seed differences](data/matched/seed_differences.csv) and the [reliability diagram](figures/Reliability.pdf).

## Run from a clean copy

Download and extract the [source ZIP](https://github.com/fatihkizik/Reliability-and-Explainability-in-Multimodal-Skin-Lesion-Classification/archive/refs/tags/v1.0.0.zip) for [release v1.0.0](https://github.com/fatihkizik/Reliability-and-Explainability-in-Multimodal-Skin-Lesion-Classification/releases/tag/v1.0.0), or clone [the repository](https://github.com/fatihkizik/Reliability-and-Explainability-in-Multimodal-Skin-Lesion-Classification) and check out that tag. In a POSIX shell, open the directory containing this README. Use CPython 3.12, pip and a fresh environment outside the project. No GPU, ISIC download, model weights, account or cloud notebook is required. Package installation requires a package index or compatible wheel cache.

```sh
python3.12 -B verify.py --strict
python3.12 -m venv ../isic-report-env
. ../isic-report-env/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -B run_public.py
python -B verify.py
```

The [manifest](MANIFEST.csv) records the byte length and SHA-256 of every other distributed file. Strict verification checks for extra files before execution, ignoring the Git administrative directory. The runner uses a fresh local Python kernel and writes to a new `generated/report-*/` directory. Open `Executed_public.ipynb` to view the results, `execution.json` for the execution record and `Aggregate_reports.zip` for the checked tables, two PDF plots, notices and checks. Keep the source notebook unchanged. Run the regular check after execution, or use a fresh extraction for strict verification.

## What can be reproduced

| Included evidence | What this workflow does |
| --- | --- |
| Training and core results | Checks the validation selection from 60 recorded configurations and reconstructs RQ1–RQ5 summaries using aggregate records. |
| Primary and post hoc comparisons | Checks 12 paired estimates, 36 seed differences, cohort subtraction and interval interpolation from 48 saved order statistics. |
| Explanations and exploratory subgroups | Reports aggregate controls and ablations, plus counts of supported or suppressed strata. No subgroup-specific outcomes are distributed. |
| Runtime | Recalculates latency summaries from archived Tesla T4 measurements and checks the historical feasibility decision. Fine-tuning was skipped and its benefit remains unmeasured. |

## Scope and access

This distribution includes the reporting code only. The original training, calibration, inference and extension scripts are excluded pending separate redistribution clearance. The public files omit raw images, clinical records, individual predictions, masks, split assignments, duplicate decisions, case panels, checkpoints, detailed small-group tables and full bootstrap distributions. There is no public download for the controlled study records.

Readers cannot reconstruct individual ranks, re-identify the pilot overlap, repeat the original resampling, audit lesion assignments, rerun Grad-CAM or reproduce GPU training from this repository. The study used the [ISIC 2019 challenge training collection](https://challenge.isic-archive.com/data/). The [evidence guide](docs/EVIDENCE.md) specifies what each result represents.

## Citation and rights

Use [CITATION.cff](CITATION.cff) for software attribution. No project-wide open-source license is granted. The original [ISIC provider credits](docs/ATTRIBUTION_ISIC2019.txt), [CC BY-NC 4.0 terms for the ISIC source material](https://creativecommons.org/licenses/by-nc/4.0/) and [DejaVu font notice](docs/DEJAVU_NOTICE.txt) remain applicable to their respective materials. See [third-party notices](docs/RIGHTS.md).
