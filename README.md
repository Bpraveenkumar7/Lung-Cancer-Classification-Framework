# Pulmonary nodule detection and radiologist suspicion on CT

This repository accompanies the revised *Cancer Investigation* manuscript. Across 888 LUNA16 CT scans, the rebuilt detector's sensitivity at one false positive per scan was 5.4% (95% CI 4.1%–6.8%). On 60 independent LUNGx patients, the automatic ensemble reached AUC 0.456 (95% CI 0.305–0.606). The results do not support a claim of reliable cancer diagnosis.

[Download CT analysis code, results and figures](Lung_CT_Public_Code.zip) · [Read the clinical and whole-CT results](CT_VALIDATION_RESULTS.md)

## Earlier diameter-only experiment and historical code

This revision accompanies an audit of three public Colab exports and a new experiment predicting LIDC reader suspicion from reference nodule diameter. The new benchmark uses real public annotations. Its probability target is a reader-rating event among eligible nodules. A patient is positive if at least one annotated nodule reaches the high-suspicion category.



[Download the complete reproducibility code](Lung_CT_Reproducibility_Code.zip) · [Original three-stage code at the audited commit](https://github.com/Bpraveenkumar7/B-praveen-kumar-and-B-Eswara-Reddy-Lung-Cancer-detection-and-Classification/tree/644ea282dcbe984904c1a58143bf0b8e0790e459)

## Held-out reader-rating results

| Diameter-only endpoint | Test sample | Positive | AUROC (95% patient-bootstrap CI) | Brier score |
|---|---:|---:|---:|---:|
| Clearly low (median ≤2) vs high (≥4) nodule suspicion | 108 nodules, 73 patients | 53 | 0.961 (0.920–0.989) | 0.077 |
| At least one high-suspicion nodule per classifiable patient | 56 patients | 43 | 0.939 (0.837–1.000) | 0.072 |
| Nodule suspicion with median ≥3 counted positive | 228 nodules, 121 patients | 152 | 0.720 (0.647–0.785) | 0.192 |

Of 1,171 reference nodules with eligible ratings, 650 had intermediate medians. These held-out results use reference diameter and reader suspicion. The archived 99.34% figure summarizes selected nodule-versus-background patches, and the public Phase 3 export uses test labels in threshold selection. The full-volume and external clinical results for reconstructed methods are now available at the top of this page.

[Full estimates](benchmark.json) · [Rating distribution](ratings.png) · [Reliability diagram](reliability.png) · [Bin counts](reliability.csv) · [Image model validation protocol](VALIDATION.md)

## Reproduce the measured results

Use Python 3.12. From a clone of this repository, run the commands below from the repository root. In the downloadable archive, start inside revision/. The first run retrieves three small, version-pinned public tables and checks SHA-256 digests. For an offline run, place the matching source files in `data/` using the filenames in `ratings_benchmark.py`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python ratings_benchmark.py --data data --out results
python segmentation_size.py
python -m unittest -v test_audit
```

In the ZIP, the `revision/results/` folder contains the actual benchmark estimates, patient-bootstrap intervals, fitted coefficients, paired model comparisons, reliability-bin counts and figure. `segmentation_size.json` is an analytic count for the archived binary-mask network. The three original source files are in the ZIP under historical/ and are also available at the source link above.

## Inputs and analysis choices

1. The LUNA16 reference table supplies series UID, world-coordinate centre and diameter (mm). The companion reader table is derived from pylidc annotation clusters. Its upstream matching notebook chooses the first cluster within half a reference diameter if more than one qualifies. This analysis uses the individual ratings and ignores the upstream binary label. Reference and rating records are joined by series UID and three world coordinates rounded to 0.0001 mm, with a uniqueness check.
2. Ratings qualify when three or four values in the range 1–5 are recorded. Four nodules lack matched ratings and eleven rows contain more than four entries. These have unknown suspicion. Median ≤2 is low, median ≥4 is high and intermediate values are excluded from the strict nodule analysis. A separately refitted sensitivity analysis labels all eligible medians ≥3 positive. The two analyses use different case mixes.
3. The DeepLung public mapping supplies patient IDs. All series for a patient receive the same partition by SHA-256 of a fixed salt and patient ID, with one residue out of five assigned to test. No case balancing is performed. The underlying reference contains annotated nodules only. A patient-level positive requires any high-rated nodule. A negative requires every reference nodule to have a low rating. All other patients are unresolved. The patient predictor is maximum reference diameter across that patient's nodules, in a separately fitted model.
4. Each task fits L2 logistic regression to natural log diameter on the development patients and evaluates a fixed 0.5 threshold. On the strict nodule test set, a histogram gradient-boosted model uses the same diameter, patients and endpoints. The constant-probability reference uses the training event fraction. The test set is used for assessment only. Paired differences share each resampled set of patients.
5. The 95% intervals are percentile intervals over 2,000 patient draws with replacement, including all of each sampled patient's observations and freezing the trained model. Each metric reports its usable draw count. Reliability curves use five fixed equal-width bins; counts are in the CSV. Calibration-in-the-large fits an intercept with the logit score as offset. The slope is from a joint intercept/slope fit. These are descriptive test assessments, with no test-set recalibration.

## Audit an image-model run

```sh
python pipeline_audit.py split exposure.csv mapping.csv
python pipeline_audit.py froc-inputs processed_scans.csv candidates.csv expected_scans.csv froc_inputs
```

| Input | Required columns and meaning |
|---|---|
| exposure.csv | `seriesuid,stage,role`; one record per series, stage and use. Stage takes `segmentation`, `detection` or `classification`. Role takes `train`, `validation`, `calibration`, `threshold` or `test`. Record actual supervised upstream and fine-tuning exposure. |
| mapping.csv | `seriesuid,patient_id`; each series maps to exactly one stable patient. Include repeat series and visits. |
| processed_scans.csv | `seriesuid,status`; log each expected volume, including scans with zero proposals. A failed scan needs resolution and transparent reporting. |
| candidates.csv | `seriesuid,coordX,coordY,coordZ,probability`; one automatically generated finding per row. Coordinates are physical millimetres. Higher scores indicate greater nodule suspicion. |
| expected_scans.csv | `seriesuid` with all prespecified test scans, independent of predictions. |

The split command checks the final classification test set against upstream training, validation, calibration and threshold use and checks whether all stages have the same held-out patients. It can only assess exposure included in the manifest. The FROC command validates scan coverage and generates `CADResults.csv` and a headerless series list. Use the challenge evaluator and its included/excluded reference files to compute FROC and its bootstrap bands. An export alone is not a measured detection score.

## Original run and outstanding imaging evidence

The public archive contains notebook exports with hard-coded Colab paths and missing helper definitions. It references `Objective-1-2025/LUNA-16/phase1_improved_combo_fixed.h5` and a phase 2 checkpoint copied from `best_nodule_segmentation_model_87.5_dice.h5`. It supplies no frozen AlexNet weights, fitted ensemble, per-case predictions, verified split files or GPU profile. The supplementary benchmark does not depend on those missing files. See VALIDATION.md for the full-volume evaluation design.

Public sources: [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/), [LUNA16](https://luna16.grand-challenge.org/Data/), [reader-table derivation](https://github.com/deep-learning-with-pytorch/dlwpt-code/blob/d6c0210143daa133bbdeddaffc8993b1e17b5174/generate_annotations_with_malignancy.ipynb), [patient mapping](https://github.com/uci-cbcl/DeepLung/blob/caa79ca248e0684bd2b2df844c868eb772cf5012/nodcls/data/LIDC-IDRI-mappingLUNA16).

