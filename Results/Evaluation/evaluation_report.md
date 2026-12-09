#  ResNet50 Complete Evaluation Report

- Evaluation created (UTC): 2026-12-08T18:17:51.573138+00:00
- Model checkpoint: `/content/mydrive/MyDrive/Vehicle_Make_Model_Project/models/resnet50_best.pth`
- Device: `cpu`
- Test images evaluated: 544
- Number of configured classes: 19
- Input size: 256 × 256
- The test split was not used for training, early stopping, or checkpoint selection.

## Overall test metrics

| Metric | Score |
|---|---:|
| Accuracy | 0.9743 (97.43%) |
| Top5 Accuracy | 0.9945 (99.45%) |
| Balanced Accuracy | 0.9722 (97.22%) |
| Macro Precision | 0.9743 (97.43%) |
| Macro Recall | 0.9722 (97.22%) |
| Macro F1 | 0.9723 (97.23%) |
| Micro Precision | 0.9743 (97.43%) |
| Micro Recall | 0.9743 (97.43%) |
| Micro F1 | 0.9743 (97.43%) |
| Weighted Precision | 0.9763 (97.63%) |
| Weighted Recall | 0.9743 (97.43%) |
| Weighted F1 | 0.9744 (97.44%) |

## Confidence diagnostics

- Expected calibration error (ECE): 0.0869
- Multiclass Brier score: 0.0491
- Mean maximum softmax confidence: 0.8887

## Per-class support and performance

| Class | Support | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Daiatsu_Core | 29 | 1.0000 | 0.9655 | 0.9825 |
| Daiatsu_Mira | 23 | 0.9500 | 0.8261 | 0.8837 |
| Honda_City_aspire | 32 | 1.0000 | 1.0000 | 1.0000 |
| Honda_civic_2007 | 27 | 1.0000 | 1.0000 | 1.0000 |
| Honda_civic_2018 | 24 | 1.0000 | 1.0000 | 1.0000 |
| Suzuki_alto_2007 | 30 | 1.0000 | 0.9667 | 0.9831 |
| Suzuki_alto_2019 | 20 | 1.0000 | 1.0000 | 1.0000 |
| Suzuki_cultus_2018 | 44 | 1.0000 | 0.9773 | 0.9885 |
| Suzuki_cultus_2019 | 25 | 1.0000 | 0.9200 | 0.9583 |
| Suzuki_highroof | 22 | 0.9167 | 1.0000 | 0.9565 |
| Suzuki_Mehran | 39 | 0.9512 | 1.0000 | 0.9750 |
| Suzuki_swift | 27 | 1.0000 | 1.0000 | 1.0000 |
| Suzuki_wagonR_2015 | 27 | 1.0000 | 0.9630 | 0.9811 |
| Toyota_Aqua | 25 | 0.8333 | 1.0000 | 0.9091 |
| Toyota_corolla_2007 | 26 | 0.8929 | 0.9615 | 0.9259 |
| Toyota_corolla_2011 | 32 | 0.9677 | 0.9375 | 0.9524 |
| Toyota_corolla_2016 | 47 | 1.0000 | 1.0000 | 1.0000 |
| Toyota_Hiace_2012 | 23 | 1.0000 | 1.0000 | 1.0000 |
| Toyota_Passo | 22 | 1.0000 | 0.9545 | 0.9767 |

## Classes without test samples

None — all 19 classes have test support.

## Day/night analysis



## Files generated

- `overall_metrics.json` — overall test metrics.
- `per_class_metrics.csv` — class-wise precision, recall, F1 and support.
- `classification_report.txt` — scikit-learn classification report.
- `test_predictions.csv` — true class, confidence and Top-5 predictions per image.
- `misclassified_predictions.csv` — incorrect predictions.
- `confusion_matrix_raw.csv` and `confusion_matrix_normalized.csv` — confusion matrices.
- `confidence_metrics.json` and `confidence_calibration_bins.csv` — confidence diagnostics.
- `misclassified_examples/` — copies of up to 100 incorrect test images for manual review.
- PNG figures — confusion matrices, per-class F1, reliability diagram and error contact sheet.
