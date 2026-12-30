# Power Outage Prediction Using VIIRS and EDF Power Plants logs
This project was made late 2026 as a research for a Nile university course and focuses on delivering what is named in the header. Since the project was made long time ago, some of the data and methodology has gone missing, and so we focuses on finishing what was left of the .ipynb files we could find and reconstructing the original methodology in the final paper. 

## Completed Old .ipynb files

The methodology consisted of getting the VIIRS data in france, getting log data for powerplants in France in the same time as VIIRS, and making the assumption that when a power outage is happening in a powerplant so will the surrounding area of said powerplant. 

### Primary artifacts

| File | Purpose |
|---|---|
| `EDF_Monthly_Outage_Aggregation.ipynb` | Combining the VIIRS Data with the merged location and log dataset|
| `EDF_Plant_Location_Matching.ipynb` | Matching every row in the log data with a longitude and latituded on the map|
| `EDF_VIIRS_Modeling.ipynb` | Combining the VIIRS Data with the merged location and log dataset |
| `Original Dataset/Export_complet_toutes_versions.csv` | Original log data with every feature seperated by semicolon |
| `viirs Data combined/viirs_combined_cleaned.csv` | VIIRS data but prob will not be uploaded to github since it is 2GB |
| `Global Power Plants with Location/global_power_plant_database.csv` | Power Plants location dataset |

# Results

The result from the "completed version" of this methodology was unsatisfying hence why a recreation of what was done in the paper.

## EDF–VIIRS Power-Outage Paper Methodology Replication

We reconstructed the EDF–VIIRS 2023 power-outage analysis using the original EDF export and surviving VIIRS nearest-plant data.

### Primary artifacts

| File | Purpose |
|---|---|
| `ORIGINAL_DATASET_REPLICATION.md` | Final methodology, audit, metrics, and paper comparison |
| `original_dataset_paper_replication.py` | Reproducible EDF–VIIRS holdout/CV/PCA clustering pipeline |
| `original_dataset_classification.py` | Auxiliary outage-occurrence classification |
| `original_dataset_paper_fused_monthly.csv` | Final 987-row monthly EDF–VIIRS modeling table |
| `original_dataset_2023_latest_events.csv` | Latest nuclear 2023 event-version audit |
| `original_dataset_monthly_outages.csv` | Union-based monthly EDF outage targets |
| `EDF_Monthly_Outage_Aggregation.ipynb` | EDF monthly aggregation notebook |
| `EDF_Plant_Location_Matching.ipynb` | Plant-name/location matching notebook |
| `EDF_VIIRS_Modeling.ipynb` | Final modeling notebook |
| `Original Dataset/Export_complet_toutes_versions.csv` | Original 273,284-row EDF export |
| `viirs Data combined/viirs_combined_cleaned.csv` | Cleaned VIIRS centroid dataset |
| `research Papers/Final Paper.pdf` | Original final paper |

### Reconstructed holdout results

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Random Forest | 145.9669 h | 75.9881 h | 0.8259 |
| k-NN | 204.7458 h | 125.0641 h | 0.6575 |
| XGBoost | 159.1558 h | 76.8447 h | 0.7930 |

These results use only October and November because December VIIRS data is missing.

### Forward-chaining cross-validation

| Model | CV RMSE | CV MAE | CV R² |
|---|---:|---:|---:|
| Random Forest | 302.2588 h | 222.8580 h | 0.2765 |
| k-NN | 291.2653 h | 209.1411 h | 0.3295 |
| XGBoost | 372.3158 h | 272.4388 h | -0.1104 |

### Outage-occurrence classification

| Model | Accuracy | Balanced Accuracy | ROC-AUC |
|---|---:|---:|---:|
| Random Forest | 93.01% | 92.12% | 95.78% |
| k-NN | 86.71% | 85.57% | 91.19% |
| XGBoost | 94.41% | 92.45% | 98.67% |

These are auxiliary metrics and do not validate the paper's reported regression accuracy.

### Comparison with the paper

The paper reports:

| Model | Paper RMSE | Paper R² |
|---|---:|---:|
| Random Forest | 6.6 h | 0.66 |
| k-NN | 7.8 h | 0.49 |
| XGBoost | 6.0 h | 0.72 |

The reconstruction does not reproduce those values. The paper's event count, filtered row count, December test set, correction stages, tuning artifacts, and original predictions are missing or inconsistent in the workspace.

### Re-run

```bash
python3 original_dataset_paper_replication.py
python3 original_dataset_classification.py
```

### Final data-note

The original EDF export has 273,284 rows. A latest-version nuclear 2023 interpretation produces 14,697 identifiers, while the paper claims 4,414. The surviving available nearest-plant VIIRS join produces 987 monthly fused rows, not the paper's claimed 1,278,544 filtered rows.
