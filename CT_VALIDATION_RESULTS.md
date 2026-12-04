# Whole-CT pulmonary nodule detection and independent clinical testing

The rebuilt model was evaluated from public images after the original weights, patient partitions and per-case predictions were lost. The historical 99.34% measured nodule-versus-background patch classification.

## LUNA16 whole-volume detection

On 888 CT scans from 887 patients, including 287 scans without reference nodules, sensitivity at one false positive per scan was 0.054 (95% CI 0.041–0.068). Across the seven official operating points, mean sensitivity was 0.074 (95% CI 0.062–0.087) for the rebuilt detector, 0.029 (95% CI 0.020–0.038) for raw contrast on identical candidates and 0.834 (95% CI 0.808–0.858) for archived DeepLung predictions on the same scans. The reference contained 1,186 nodules. DeepLung used its own training procedure.

| False positives per CT | Boosted detector | Raw contrast, same candidates | Archived DeepLung |
|---|---:|---:|---:|
| 0.125 | 0.014 (0.008–0.022) | 0.013 (0.007–0.021) | 0.662 (0.612–0.702) |
| 0.25 | 0.022 (0.013–0.032) | 0.016 (0.009–0.027) | 0.746 (0.706–0.778) |
| 0.5 | 0.037 (0.027–0.049) | 0.022 (0.014–0.031) | 0.815 (0.782–0.844) |
| 1 | 0.054 (0.041–0.068) | 0.024 (0.016–0.034) | 0.864 (0.840–0.890) |
| 2 | 0.081 (0.065–0.098) | 0.030 (0.020–0.041) | 0.902 (0.878–0.924) |
| 4 | 0.121 (0.101–0.145) | 0.041 (0.029–0.054) | 0.918 (0.897–0.938) |
| 8 | 0.186 (0.160–0.213) | 0.054 (0.040–0.068) | 0.932 (0.911–0.951) |
| Seven-rate mean | 0.074 (0.062–0.087) | 0.029 (0.020–0.038) | 0.834 (0.808–0.858) |

Changing only the candidate ranking from raw contrast to gradient boosting changed mean sensitivity by +0.045 (paired 95% CI 0.030 to 0.061) on 888 CT scans. Ten official outer folds were used. Each test patient's other scans were excluded from model fitting, stacking and calibration for that fold. Uncertainty intervals resampled whole patients. The archived comparator used independently published marks and a different training procedure.

## Reader suspicion on LIDC

After automatic detection and local-feature classification, the nodule-level AUC for reader suspicion was 0.685 (95% CI 0.652–0.719) on 521 strictly rated nodules, including 258 high-suspicion targets. Missed nodules received zero. At patient level, AUC was 0.547 (95% CI 0.465–0.625) on 274 classifiable patients, 206 of whom had a high-suspicion target. Scans without a rated reference lesion had no observable suspicion endpoint.

On the same 521 strictly rated nodules from 358 patients, AUC (95% CI) was 0.940 (0.917–0.961) for the ensemble, 0.944 (0.922–0.963) for its calibrated CNN alone, 0.947 (0.926–0.965) for reference diameter and 0.929 (0.903–0.951) for the compact ConvNeXt-style model. The paired AUC difference between the ensemble and compact ConvNeXt-style model was +0.011 (95% CI -0.010 to 0.032). On the 73 LUNGx nodules evaluated at supplied centres, the compact model gave AUC 0.628 (0.497–0.744). The paired difference for the ensemble minus this model was -0.056 (95% CI -0.176 to 0.057).

When a median reader score of 3 counted as positive, a freshly trained ensemble reached AUC 0.643 (0.604–0.683) on 1,171 eligible nodules (787 positive). The strict and inclusive analyses use different eligibility rules and case mixes. Excluding the two suspicious LUNGx diagnoses left 34 positive and 37 benign nodules. The strict model evaluated at supplied centres gave AUC 0.589 (0.464–0.715) on these 71 targets.

## External clinical results

LUNGx supplied diagnoses for 73 designated test nodules in 60 patients. The size-matched challenge had 36 positive nodules and 30 positive patients, including two suspicious diagnoses counted as positive under the challenge convention. The reconstructed CT ensemble achieved nodule AUC 0.571 (95% CI 0.445–0.700) at supplied centres. With five automatic detections per scan, its patient AUC was 0.456 (0.305–0.606). At 5 mm and 10 mm matching radii, these marks localized 7 and 12 of the 73 designated nodules, respectively. The independent external test used the detector frozen after development on the original 167-scan reconstruction roster. Its nodule scores at supplied centres averaged 0.748, the observed positive fraction was 0.493, and the Brier score was 0.361 (0.276–0.447). These results do not establish reliable diagnosis or calibration for clinical screening.

## Binary lung masks and processing time

On 55 compact CTs, Dice overlap with the combined organizer lung labels 3 and 4 was 0.831 (95% CI 0.821–0.839) and mean intersection over union was 0.712 (0.699–0.724). Median time from locally stored compact CT to an intensity-based patient score was 0.93 seconds (IQR 0.84–1.07) on a single AMD EPYC 7763 CPU worker. Image transfer, DICOM conversion and neural inference were outside the timing interval.

## Sources and reproduction

[Download the Python source, tables, figures and reproduction instructions](Lung_CT_Public_Code.zip). The archive README gives Python and package versions, official data sources, preparation commands, model fitting and scoring commands. Its checksums cover every member. The historical code is available at its immutable revision. Private validation files are reserved for author review.

[LUNA16 data](https://zenodo.org/records/3723295) · [LUNA16 evaluation protocol](https://luna16.grand-challenge.org/Evaluation/) · [LUNGx clinical test](https://www.cancerimagingarchive.net/collection/spie-aapm-lung-ct-challenge/) · [Original code exports](https://github.com/Bpraveenkumar7/B-praveen-kumar-and-B-Eswara-Reddy-Lung-Cancer-detection-and-Classification/tree/644ea282dcbe984904c1a58143bf0b8e0790e459) · [ConvNeXt architecture](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html)
