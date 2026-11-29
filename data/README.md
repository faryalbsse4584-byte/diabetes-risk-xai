# Dataset Information

Raw CSV files are not tracked in this repository to keep it lightweight. Download them from the links below and place them in this `data/` folder (or in Google Drive if running in Google Colab).

## 1. Primary Dataset: CDC BRFSS Diabetes Health Indicators
- **Source (Kaggle):** https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
- **Mirror (UCI):** https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
- **File Used:** `diabetes_binary_health_indicators_BRFSS2015.csv`
- **Size:** 253,680 records, 21 clinical and lifestyle features
- **Target:** `Diabetes_binary` (`0` = No Diabetes, `1` = Prediabetes or Diabetes)
- **License:** CC0: Public Domain (anonymized, no PII)

## 2. Secondary External Validation Dataset: Pima Indians Diabetes
- **Source (Kaggle):** https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
- **File Used:** `diabetes.csv`
- **Size:** 768 clinical records, 8 medical predictor features
- **Target:** `Outcome` (`0` = Non-diabetic, `1` = Diabetic)
- **License:** CC0: Public Domain (anonymized, no PII)
