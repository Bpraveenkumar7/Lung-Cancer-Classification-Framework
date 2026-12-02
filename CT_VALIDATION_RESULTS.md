# Whole-CT testing and independent LUNGx results

[Download the analysis code, aggregate tables, figures and reproduction instructions](Lung_CT_Public_Code.zip). The historical patch experiment and the earlier diameter-only analysis are described separately in [the project README](README.md).

The original training files were lost. These experiments used newly fitted models and public CT scans. The LIDC-IDRI training outcome was radiologist-rated nodule suspicion. The independent LUNGx test used the challenge's clinical outcome labels.

| Analysis | Evaluation sample | AUROC (95% patient-bootstrap interval) |
| --- | --- | --- |
| Image ensemble predicting clearly low versus high radiologist suspicion at supplied nodule centres | 521 LUNA16 nodules | 0.940 (0.917–0.961) |
| Frozen image ensemble predicting LUNGx outcome at supplied nodule centres | 73 nodules from 60 patients | 0.571 (0.445–0.700) |
| Frozen ensemble ranking patients from five automatic CT candidates per scan | All 60 LUNGx patients | 0.456 (0.305–0.606) |

The independent test included 36 challenge-positive nodules and 30 challenge-positive patients. The known-centre ensemble's mean score was 0.748 against an observed fraction of 0.493, with Brier score 0.361. The scores do not support use as clinical malignancy probabilities. The published challenge selected size-matched nodules, so its event fraction is specific to this design.

The rebuilt contrast-based detector's interim official-protocol LUNA16 analysis covered 167 scans with 208 reference nodules. At one false positive per scan, sensitivity was 5.8% (95% interval 2.2%–9.5%). Its seven-point mean sensitivity was 6.5% (4.0%–9.3%). Archived DeepLung detections scored 87.8% (82.8%–92.8%) on the same scans. The archive records the seven operating points, the evaluation software, and the scope of each result.

The historical 99.34% summarized a balanced, selected patch experiment that included lung background. It provides no estimate of patient-level diagnostic accuracy.

[Official LUNA16 evaluation](https://luna16.grand-challenge.org/Evaluation/) · [LUNGx public images and clinical outcomes](https://www.cancerimagingarchive.net/collection/spie-aapm-lung-ct-challenge/)
