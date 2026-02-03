# Logistics Readiness Forecasting

Predictive maintenance modeling for military vehicle fleets using machine learning.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)

---

## Problem Statement

Military units face persistent challenges maintaining fleet readiness rates. Unscheduled maintenance events disrupt training cycles, degrade mission capability, and strain maintenance resources. This project develops machine learning models to predict which vehicles are most likely to experience unscheduled maintenance events, enabling proactive intervention and optimized resource allocation.

## Approach

This project implements a complete ML pipeline for binary classification:

1. **Synthetic Data Generation** - 15,000+ vehicle-month observations simulating realistic fleet maintenance patterns
2. **Feature Engineering** - Domain-specific derived features capturing maintenance risk factors
3. **Model Comparison** - Logistic Regression, Random Forest, XGBoost, and MLP classifiers with hyperparameter tuning
4. **Evaluation** - Comprehensive metrics and visualizations for model selection

## Key Results

### Model Performance Comparison

![Model Comparison](outputs/model_comparison.png)

All models achieve ~70% ROC-AUC, with tree-based ensembles capturing non-linear relationships in the data. This level of performance is suitable for operational risk stratification.

### Feature Importance

![Feature Importance](outputs/feature_importance.png)

**Top Predictive Factors:**
| Rank | Feature | Importance | Operational Implication |
|------|---------|------------|------------------------|
| 1 | Age-Service Interaction | 0.19 | Older vehicles with deferred maintenance are highest risk |
| 2 | Vehicle Age | 0.16 | Fleet age directly impacts maintenance burden |
| 3 | Months Since Service | 0.11 | Service interval compliance is critical |
| 4 | Readiness Risk Score | 0.10 | Composite organizational risk factors |
| 5 | Overdue Flag | 0.06 | Clear intervention threshold |

**Key Finding:** Service interval compliance (`months_since_last_service`) is the strongest controllable predictor. Reducing service intervals for high-risk vehicles (age > 120 months, overdue status) could significantly decrease unscheduled maintenance events.

## Quick Start

```bash
# Clone repository
git clone https://github.com/CarpenterInnovates/logistics-readiness-forecasting.git
cd logistics-readiness-forecasting

# Install dependencies
pip install -r requirements.txt

# Generate synthetic data
python src/generate_data.py

# Train models (includes hyperparameter tuning)
python src/train_models.py

# Generate evaluation visualizations
python src/evaluate.py

# Launch analysis notebook
jupyter notebook notebooks/analysis.ipynb
```

## Project Structure

```
logistics-readiness-forecasting/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── data/
│   └── synthetic_fleet_data.csv     # Generated fleet data (15K records)
├── src/
│   ├── __init__.py
│   ├── generate_data.py             # Synthetic data generation
│   ├── feature_engineering.py       # Feature creation & preprocessing
│   ├── train_models.py              # Model training pipeline
│   └── evaluate.py                  # Evaluation & visualization
├── notebooks/
│   └── analysis.ipynb               # Complete analysis walkthrough
├── models/
│   ├── logistic_regression.joblib   # Trained models
│   ├── random_forest.joblib
│   ├── xgboost.joblib
│   ├── mlp_classifier.joblib
│   ├── preprocessor.joblib          # Fitted preprocessing pipeline
│   └── metrics.joblib               # Training metrics
└── outputs/
    ├── model_comparison.png         # Performance comparison chart
    ├── confusion_matrix.png         # Confusion matrices (2x2 grid)
    ├── roc_curve.png                # Overlaid ROC curves
    └── feature_importance.png       # Top 15 features bar chart
```

## Methodology

### Data Generation

The synthetic data generator creates realistic vehicle-month observations with:

- **10 Equipment Types:** HMMWV, LMTV, FMTV, HEMTT, PLS, M1A2, Bradley, Stryker, MRAP, Paladin
- **4 Theaters:** CONUS, EUCOM, CENTCOM, INDOPACOM
- **Seasonal Effects:** Winter increases maintenance probability
- **Non-linear Relationships:** Age and service history interact; tree models outperform linear baseline

Target variable generation uses logistic probability based on domain knowledge:
- Age effect accelerates after 120 months
- Service overdue (>6 months) significantly increases risk
- Theater and season modifiers reflect operational conditions
- Supply availability and backlog create organizational risk

### Feature Engineering

Derived features capture operational risk factors:

| Feature | Formula | Rationale |
|---------|---------|-----------|
| `miles_per_hour` | miles / hours | Usage intensity indicator |
| `age_service_interaction` | age × months_since_service | Compounding risk factor |
| `overdue_flag` | 1 if service > 6 months | Binary intervention trigger |
| `high_usage_flag` | 1 if miles > 75th percentile | Equipment-type normalized |
| `fault_rate` | faults / age | Age-normalized fault frequency |
| `readiness_risk_score` | Weighted composite | Organizational risk metric |

### Model Selection

Four classifiers evaluated with 5-fold stratified cross-validation:

1. **Logistic Regression** - Linear baseline with L2 regularization
2. **Random Forest** - 500 trees, tuned depth and leaf parameters
3. **XGBoost** - Gradient boosting with tuned learning rate and depth
4. **MLP Classifier** - 2 hidden layers (64, 32), ReLU activation

Hyperparameter optimization via GridSearchCV optimizing ROC-AUC.

## Dependencies

- Python 3.10+
- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- xgboost >= 2.0.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- joblib >= 1.3.0
- jupyter >= 1.0.0

## Future Work

1. **GCSS-Army Integration** - Connect to actual maintenance data systems
2. **Survival Analysis** - Model time-to-failure distributions
3. **LSTM Networks** - Capture sequential maintenance patterns
4. **Operational Dashboard** - Deploy as decision support tool

## Author

**MAJ Aaron Carpenter** - U.S. Army Logistics Officer exploring ML applications for defense operational research.

[LinkedIn](https://linkedin.com/in/aaron-carpenter) | [GitHub](https://github.com/CarpenterInnovates)

---

*This project demonstrates machine learning techniques for predictive maintenance using synthetic data. For actual military applications, integration with authoritative data sources (GCSS-Army, LIW, etc.) would be required.*
