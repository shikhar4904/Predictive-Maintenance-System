# Predictive Maintenance using CWRU Bearing Dataset

## Overview
This project implements a machine learning–based predictive maintenance system using the real CWRU bearing fault dataset. It extracts vibration-based features and trains multiple ML models for bearing fault classification.

## Dataset
Dataset: Case Western Reserve University (CWRU) Bearing Dataset

Fault classes include:
- Normal
- Ball Fault
- Inner Race Fault
- Outer Race Fault

## Features Extracted
### Time-Domain Features
- RMS
- Peak
- Mean
- Variance
- Kurtosis
- Skewness
- Crest Factor

### Frequency-Domain Features
- FFT Energy
- Dominant Frequency
- Spectral Entropy
- Frequency Band Energy Ratio

## Models Used
- Logistic Regression
- Random Forest
- Gradient Boosting
- SVM
- XGBoost

## Technologies
- Python
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn

## How to Run

### Feature Extraction
```bash
python data_ingestion.py
```

### Model Training
```bash
python train_evaluate.py
```

## Output Files
- `cwru_real_features.csv`
- `best_model.pkl`
- `model_comparison.csv`
- `best_confusion_matrix.png`
- `feature_importance.png`

## Objective
To detect and classify bearing faults using vibration signal analysis and machine learning for predictive maintenance applications.

## Author
Shikhar Srivastava