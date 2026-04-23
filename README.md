# Optimization-Aware Stacked Ensemble for Landslide Prediction Using Optuna and BOHB

## Description

This repository presents an optimization-aware stacked ensemble framework for landslide prediction using sensor-derived geo-environmental data. The approach integrates classical machine learning models and deep learning architectures, whose hyperparameters are optimized using Optuna (Tree-structured Parzen Estimator) and Bayesian Optimization with Hyperband (BOHB).

The optimized base learners are combined through a stacking ensemble strategy to improve predictive robustness and generalization across heterogeneous landslide conditions.

Key features of this work include:

- Dual hyperparameter optimization using Optuna and BOHB
- Integration of heterogeneous learners (tree-based and neural networks)
- 15-fold stratified cross-validation for robust evaluation
- Performance assessment using Accuracy and Area Under the ROC Curve (AUROC)
- End-to-end reproducible pipeline implementation

## Dataset Information

The study uses a structured landslide dataset consisting of geo-environmental features derived from sensor and terrain data. The dataset is publicly available at:

**Source:** [Kaggle - Landslide Prediction for Muzaffarabad, Pakistan](https://www.kaggle.com/datasets/adizafar/landslide-prediction-for-muzaffarabadpakistan)

### Features include:

- **Topographic:** slope, aspect, curvature (plan/profile)
- **Hydrological:** precipitation, flow accumulation
- **Geological:** lithology
- **Vegetation:** NDVI, NDWI
- **External trigger:** earthquake intensity

The target variable is binary:

- `1` → Landslide occurrence
- `0` → No landslide

**Note:** The dataset path is user-defined. Update the file path in scripts before execution.

## Code Information

The repository is organized into modular components:

- `complete pipeline.ipynb`
  End-to-end workflow including preprocessing, optimization, stacking, and evaluation.

- `bohb_hyperparameters/`
  Scripts for BOHB-based hyperparameter optimization:
  - `neural_models.py` → MLP, BiLSTM, BiGRU
  - `tree_based_models.py` → Random Forest, XGBoost, LightGBM, CatBoost

- `optuna_hyperparameters/`
  Notebooks for Optuna-based optimization:
  - `nural_models.ipynb` → Neural network optimization
  - `treebased_models.ipynb` → Tree-based model optimization

The workflow follows:

1. Data loading and preprocessing
2. Independent model optimization (Optuna / BOHB)
3. Cross-validation evaluation
4. Stacked ensemble construction
5. Final performance assessment

## Usage Instructions

### 1. Setup

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset

- Place `preprocessed.csv` in your working directory
- Update dataset path inside scripts if required

### 3. Run Optimization

**BOHB:**

```bash
python bohb_hyperparameters/neural_models.py
python bohb_hyperparameters/tree_based_models.py
```

**Optuna:**

- Run notebooks inside `optuna_hyperparameters/`

### 4. Run Full Pipeline

Open and execute:

```
complete pipeline.ipynb
```

## Requirements

- Python ≥ 3.7
- numpy
- pandas
- scikit-learn
- torch
- xgboost
- lightgbm
- catboost
- optuna
- hpbandster
- ConfigSpace
- jupyter

## Methodology

The proposed framework follows a multi-stage pipeline:

1. **Preprocessing**
   Standardization of features using Z-score normalization.

2. **Hyperparameter Optimization**
   - **Optuna (TPE)** → performance-focused optimization
   - **BOHB** → multi-fidelity, robustness-focused optimization

3. **Model Training**
   Optimized models trained using stratified cross-validation.

4. **Stacked Ensemble Learning**
   Predictions from heterogeneous base learners combined via a meta-learner.

5. **Evaluation**
   Performance measured using Accuracy and AUROC.

## Reproducibility

All experiments are conducted using stratified cross-validation with fixed evaluation metrics.
Hyperparameter search spaces, model configurations, and evaluation procedures are explicitly defined to ensure reproducibility.

## Citations

If you use this dataset in your research, please cite:

- Farooq, A. (2023). Landslide Prediction for Muzaffarabad, Pakistan [Dataset]. Kaggle. https://www.kaggle.com/datasets/adizafar/landslide-prediction-for-muzaffarabadpakistan

## License & Contribution Guidelines

This project is released under the MIT License.

Contributions are welcome:

- Fork the repository
- Create a feature branch
- Submit a pull request
- Follow PEP 8 guidelines
- Include tests where applicable