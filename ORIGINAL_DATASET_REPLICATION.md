# EDF–VIIRS Final Replication from the Original EDF Export

## Executive summary

The original EDF export was successfully decoded and parsed. It contains 273,284 rows and is semicolon-separated, encoded as Windows-1252/Latin-1, with CRLF line endings.

The strongest repository-grounded replication uses the original EDF export, the latest 2023 nuclear event population, monthly union aggregation, the surviving VIIRS nearest-plant join, paper-style radiance features, and paper-style model hyperparameters.

The paper's reported 6-hour-scale results are not reproduced. The reconstructed holdout R² is positive for Random Forest and XGBoost, but RMSE remains roughly 146–205 hours. Forward-chaining cross-validation is substantially weaker, so the holdout result should not be treated as reliable validation.

## Dataset audit

| Item | Value |
|---|---:|
| Original EDF rows | 273,284 |
| Nuclear 2023 start rows | 28,398 |
| Unique nuclear 2023 identifiers | 14,697 |
| Latest 2023 nuclear events | 14,697 |
| Paper-claimed outage events | 4,414 |
| Surviving nearest-plant join rows | 28,568 |
| Paper-style fused monthly rows | 987 |
| Training rows | 701 |
| Test rows | 286 |
| Available test months | October and November |
| Missing test month | December |

No simple status/type/latest-version filter reproduced 4,414 exactly. The closest inactive/nuclear/fortuite-style combination was 4,265 latest identifiers, still 149 events away.

## Method used

1. Parse the original EDF semicolon CSV using CP1252/Latin-1.
2. Filter to nuclear 2023 start records.
3. Retain the latest row for each event identifier.
4. Split intervals across calendar months.
5. Merge overlapping intervals per plant-month by union.
6. Join the surviving nearest-plant VIIRS radiance table.
7. Aggregate monthly radiance mean, variance, standard deviation, minimum, maximum, skewness, and kurtosis.
8. Add log transforms, month variables, seasonal and coastal indicators, coordinates, and VIIRS distance.
9. Train on January–September and test on October–November.
10. Benchmark Random Forest, k-NN, and XGBoost.
11. Evaluate five-fold forward-chaining cross-validation.
12. Apply PCA and k-means clustering.

## Holdout regression results

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Random Forest | 145.9669 h | 75.9881 h | 0.8259 |
| k-NN | 204.7458 h | 125.0641 h | 0.6575 |
| XGBoost | 159.1558 h | 76.8447 h | 0.7930 |

These values are only for the surviving 8-month data. October–December testing could not be completed because December VIIRS data is absent.

## Forward-chaining cross-validation

| Model | Mean CV RMSE | Mean CV MAE | Mean CV R² |
|---|---:|---:|---:|
| Random Forest | 302.2588 h | 222.8580 h | 0.2765 |
| k-NN | 291.2653 h | 209.1411 h | 0.3295 |
| XGBoost | 372.3158 h | 272.4388 h | -0.1104 |

The holdout result is much weaker under forward-chaining validation. This indicates the holdout R² should not be interpreted as robust generalization.

## Outage-occurrence classification

| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 93.01% | 92.12% | 92.16% | 88.68% | 90.38% | 95.78% |
| k-NN | 86.71% | 85.57% | 82.69% | 81.13% | 81.90% | 91.19% |
| XGBoost | 94.41% | 92.45% | 100.00% | 84.91% | 91.84% | 98.67% |

Test positive rate: 37.06%.

These classification scores are auxiliary and may be optimistic due to plant identity and time structure in the small fused table. They should not be presented as evidence that the paper's regression result is reproducible.

## Paper comparison

| Model | Paper RMSE | Paper R² | Reproduction RMSE | Reproduction R² |
|---|---:|---:|---:|---:|
| Random Forest | 6.6 h | 0.66 | 145.9669 h | 0.8259 |
| k-NN | 7.8 h | 0.49 | 204.7458 h | 0.6575 |
| XGBoost | 6.0 h | 0.72 | 159.1558 h | 0.7930 |

Main differences:

- The paper uses 1,278,544 filtered fused rows; this replication uses 987 monthly rows.
- The paper reports October–December testing; only October–November are available.
- The paper claims 4,414 events; latest nuclear 2023 identifiers in the original export are 14,697.
- The paper's correction and filtering stages are not stored.
- Monthly cross-validation is weaker than the partial holdout.
- The paper's figures are pending and no original predictions or tuning artifacts survive.

## Clustering

PCA retained 93.47% of variance across 10 components.

| k | Silhouette | Davies-Bouldin |
|---:|---:|---:|
| 3 | 0.2300 | 1.6672 |
| 4 | 0.2680 | 1.5007 |
| 5 | 0.2864 | 1.5876 |
| 6 | 0.3244 | 1.4008 |
| 7 | 0.3518 | 1.2782 |

k = 7 is the best silhouette and k = 7 also gives the lowest Davies-Bouldin value here. It does not reproduce the paper's k = 5 claim.

## Important interpretation

The original EDF export improves the reconstructed holdout metrics but does not prove that the paper's exact results are correct or reproducible. The positive holdout R² can be misleading because:

- The test set has only 286 rows from October–November.
- Month and plant identity are strong repeated features.
- The target includes large long-duration status intervals.
- December is missing.
- Forward-chaining CV produces much worse R².

## Final data lineage

- Original EDF source: `Original Dataset/Export_complet_toutes_versions.csv`
- Latest EDF event audit: `original_dataset_2023_latest_events.csv`
- Monthly EDF union targets: `original_dataset_monthly_outages.csv`
- Final monthly EDF–VIIRS table: `original_dataset_paper_fused_monthly.csv`
- Replication script: `original_dataset_paper_replication.py`
- Classification script: `original_dataset_classification.py`
