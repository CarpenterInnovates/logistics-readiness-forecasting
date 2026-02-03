"""
Model Training Pipeline for Logistics Readiness Forecasting

Trains and compares multiple classification models for predicting
unscheduled maintenance events. Uses GridSearchCV for hyperparameter
tuning with stratified k-fold cross-validation.

Author: MAJ Aaron Carpenter
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple, List
import warnings
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, make_scorer
)

# Try to import XGBoost, fall back to sklearn GradientBoosting if not available
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    warnings.warn("XGBoost not available, using sklearn GradientBoostingClassifier")

from feature_engineering import load_and_prepare_data


# Configuration
RANDOM_SEED = 42
CV_FOLDS = 5
N_JOBS = -1  # Use all available cores


def get_model_configs() -> Dict[str, Dict[str, Any]]:
    """
    Define model configurations with hyperparameter grids.

    Returns:
        Dictionary of model names to configuration dicts
    """
    configs = {
        'Logistic Regression': {
            'model': LogisticRegression(
                random_state=RANDOM_SEED,
                max_iter=1000,
                solver='lbfgs'
            ),
            'param_grid': {
                'C': [0.01, 0.1, 1.0, 10.0],
                'penalty': ['l2'],
            },
            'description': 'Baseline linear model'
        },
        'Random Forest': {
            'model': RandomForestClassifier(
                random_state=RANDOM_SEED,
                n_estimators=500,
                n_jobs=N_JOBS
            ),
            'param_grid': {
                'max_depth': [8, 12, 16, 20],
                'min_samples_leaf': [2, 5, 10],
                'min_samples_split': [2, 5, 10],
            },
            'description': 'Ensemble of decision trees with bagging'
        },
        'MLP Classifier': {
            'model': MLPClassifier(
                random_state=RANDOM_SEED,
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.1,
                solver='adam',
                activation='relu'
            ),
            'param_grid': {
                'hidden_layer_sizes': [(64, 32), (128, 64), (100, 50)],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate_init': [0.001, 0.01],
            },
            'description': 'Neural network with 2 hidden layers'
        },
    }

    # Add XGBoost or fallback to sklearn GradientBoosting
    if XGBOOST_AVAILABLE:
        configs['XGBoost'] = {
            'model': XGBClassifier(
                random_state=RANDOM_SEED,
                n_jobs=N_JOBS,
                use_label_encoder=False,
                eval_metric='logloss',
                verbosity=0
            ),
            'param_grid': {
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [4, 6, 8],
                'n_estimators': [200, 300, 500],
                'subsample': [0.8, 1.0],
            },
            'description': 'Gradient boosting with XGBoost implementation'
        }
    else:
        configs['Gradient Boosting'] = {
            'model': GradientBoostingClassifier(
                random_state=RANDOM_SEED,
            ),
            'param_grid': {
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [4, 6, 8],
                'n_estimators': [200, 300, 500],
                'subsample': [0.8, 1.0],
            },
            'description': 'Gradient boosting classifier'
        }

    return configs


def train_model_with_cv(
    model: Any,
    param_grid: Dict[str, List],
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int = CV_FOLDS,
    scoring: str = 'roc_auc'
) -> Tuple[Any, Dict[str, Any], Dict[str, float]]:
    """
    Train model with grid search cross-validation.

    Args:
        model: Sklearn-compatible model
        param_grid: Hyperparameter grid
        X_train: Training features
        y_train: Training labels
        cv_folds: Number of CV folds
        scoring: Scoring metric for optimization

    Returns:
        Tuple of (best_model, best_params, cv_scores)
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)

    grid_search = GridSearchCV(
        model,
        param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=N_JOBS,
        refit=True,
        return_train_score=True,
        verbose=0
    )

    grid_search.fit(X_train, y_train)

    # Extract CV scores
    cv_scores = {
        'best_cv_score': grid_search.best_score_,
        'cv_scores_mean': grid_search.cv_results_['mean_test_score'].max(),
        'cv_scores_std': grid_search.cv_results_['std_test_score'][
            grid_search.cv_results_['mean_test_score'].argmax()
        ],
    }

    return grid_search.best_estimator_, grid_search.best_params_, cv_scores


def evaluate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray
) -> Dict[str, float]:
    """
    Evaluate model on given data.

    Args:
        model: Trained model
        X: Features
        y: True labels

    Returns:
        Dictionary of metrics
    """
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    return {
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred),
        'recall': recall_score(y, y_pred),
        'f1': f1_score(y, y_pred),
        'roc_auc': roc_auc_score(y, y_proba),
    }


def train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path = None
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, float]], Dict[str, Dict[str, Any]]]:
    """
    Train all models and collect results.

    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        output_dir: Directory to save models

    Returns:
        Tuple of (models_dict, metrics_dict, best_params_dict)
    """
    model_configs = get_model_configs()
    models = {}
    metrics = {}
    best_params = {}

    print("\n" + "="*60)
    print("MODEL TRAINING")
    print("="*60)

    for name, config in model_configs.items():
        print(f"\n{'='*40}")
        print(f"Training: {name}")
        print(f"Description: {config['description']}")
        print(f"{'='*40}")

        # Train with cross-validation
        print("Running GridSearchCV...")
        best_model, params, cv_scores = train_model_with_cv(
            config['model'],
            config['param_grid'],
            X_train,
            y_train
        )

        print(f"Best CV Score (ROC-AUC): {cv_scores['best_cv_score']:.4f} "
              f"(+/- {cv_scores['cv_scores_std']:.4f})")
        print(f"Best Parameters: {params}")

        # Evaluate on test set
        test_metrics = evaluate_model(best_model, X_test, y_test)
        train_metrics = evaluate_model(best_model, X_train, y_train)

        print(f"\nTest Set Performance:")
        print(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
        print(f"  Precision: {test_metrics['precision']:.4f}")
        print(f"  Recall:    {test_metrics['recall']:.4f}")
        print(f"  F1 Score:  {test_metrics['f1']:.4f}")
        print(f"  ROC-AUC:   {test_metrics['roc_auc']:.4f}")

        # Store results
        models[name] = best_model
        metrics[name] = {
            'train': train_metrics,
            'test': test_metrics,
            'cv': cv_scores
        }
        best_params[name] = params

        # Save model
        if output_dir:
            model_path = output_dir / f"{name.lower().replace(' ', '_')}.joblib"
            joblib.dump(best_model, model_path)
            print(f"\nModel saved to: {model_path}")

    return models, metrics, best_params


def print_model_comparison(metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Print formatted model comparison table.

    Args:
        metrics: Dictionary of model metrics

    Returns:
        Comparison DataFrame
    """
    print("\n" + "="*60)
    print("MODEL COMPARISON (Test Set)")
    print("="*60)

    comparison_data = []
    for name, m in metrics.items():
        test_m = m['test']
        comparison_data.append({
            'Model': name,
            'Accuracy': test_m['accuracy'],
            'Precision': test_m['precision'],
            'Recall': test_m['recall'],
            'F1': test_m['f1'],
            'ROC-AUC': test_m['roc_auc'],
        })

    df = pd.DataFrame(comparison_data)
    df = df.set_index('Model')

    # Format for display
    print(df.round(4).to_string())

    # Identify best model
    best_model = df['ROC-AUC'].idxmax()
    print(f"\nBest Model (by ROC-AUC): {best_model}")
    print(f"ROC-AUC: {df.loc[best_model, 'ROC-AUC']:.4f}")

    return df


def get_feature_importances(
    model: Any,
    feature_names: List[str],
    model_name: str
) -> pd.DataFrame:
    """
    Extract feature importances from tree-based model.

    Args:
        model: Trained model
        feature_names: List of feature names
        model_name: Name of the model

    Returns:
        DataFrame with feature importances
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        return None

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)

    return importance_df


def main():
    """Run complete training pipeline."""
    project_root = Path(__file__).parent.parent
    data_path = project_root / 'data' / 'synthetic_fleet_data.csv'
    output_dir = project_root / 'models'

    # Load and prepare data
    X_train, X_test, y_train, y_test, preprocessor, feature_names, df = load_and_prepare_data(
        data_path=data_path,
        save_preprocessor=True,
        output_dir=output_dir
    )

    # Train all models
    models, metrics, best_params = train_all_models(
        X_train, y_train,
        X_test, y_test,
        output_dir=output_dir
    )

    # Print comparison
    comparison_df = print_model_comparison(metrics)

    # Save metrics
    metrics_path = output_dir / 'metrics.joblib'
    joblib.dump({
        'metrics': metrics,
        'best_params': best_params,
        'feature_names': feature_names
    }, metrics_path)
    print(f"\nMetrics saved to: {metrics_path}")

    # Get feature importances from best tree-based model
    tree_models = ['Random Forest', 'XGBoost', 'Gradient Boosting']
    for model_name in tree_models:
        if model_name in models:
            importance_df = get_feature_importances(
                models[model_name],
                feature_names,
                model_name
            )
            if importance_df is not None:
                print(f"\n{'='*40}")
                print(f"Feature Importances ({model_name})")
                print('='*40)
                print(importance_df.head(15).to_string(index=False))

                importance_path = output_dir / 'feature_importances.joblib'
                joblib.dump({
                    'importances': importance_df,
                    'model_name': model_name
                }, importance_path)
            break

    return models, metrics, best_params, feature_names


if __name__ == '__main__':
    main()
