"""
Model Evaluation and Visualization for Logistics Readiness Forecasting

Generates comprehensive visualizations comparing model performance:
- Model comparison bar chart
- Confusion matrices
- ROC curves
- Feature importance chart

Author: MAJ Aaron Carpenter
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple
import joblib
import warnings

# Set matplotlib backend before importing pyplot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

from feature_engineering import load_and_prepare_data, get_feature_importance_names

# Suppress warnings
warnings.filterwarnings('ignore')

# Plot styling
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6']
FIGSIZE_LARGE = (14, 10)
FIGSIZE_MEDIUM = (12, 8)
FIGSIZE_SMALL = (10, 6)


def load_models_and_data(
    project_root: Path
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Load trained models and prepared data.

    Args:
        project_root: Project root directory

    Returns:
        Tuple of (models, X_train, X_test, y_train, y_test, feature_names)
    """
    models_dir = project_root / 'models'
    data_path = project_root / 'data' / 'synthetic_fleet_data.csv'

    # Load data
    X_train, X_test, y_train, y_test, _, feature_names, _ = load_and_prepare_data(
        data_path=data_path,
        save_preprocessor=False,
        output_dir=None
    )

    # Load models
    model_files = {
        'Logistic Regression': 'logistic_regression.joblib',
        'Random Forest': 'random_forest.joblib',
        'MLP Classifier': 'mlp_classifier.joblib',
    }

    # Check for XGBoost or Gradient Boosting
    xgb_path = models_dir / 'xgboost.joblib'
    gb_path = models_dir / 'gradient_boosting.joblib'
    if xgb_path.exists():
        model_files['XGBoost'] = 'xgboost.joblib'
    elif gb_path.exists():
        model_files['Gradient Boosting'] = 'gradient_boosting.joblib'

    models = {}
    for name, filename in model_files.items():
        model_path = models_dir / filename
        if model_path.exists():
            models[name] = joblib.load(model_path)
            print(f"Loaded: {name}")

    return models, X_train, X_test, y_train, y_test, feature_names


def calculate_all_metrics(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray
) -> pd.DataFrame:
    """
    Calculate metrics for all models.

    Args:
        models: Dictionary of trained models
        X_test: Test features
        y_test: Test labels

    Returns:
        DataFrame with metrics for each model
    """
    metrics_list = []

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics_list.append({
            'Model': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_proba),
        })

    return pd.DataFrame(metrics_list)


def plot_model_comparison(
    metrics_df: pd.DataFrame,
    output_path: Path
) -> None:
    """
    Create grouped bar chart comparing model performance.

    Args:
        metrics_df: DataFrame with model metrics
        output_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=FIGSIZE_MEDIUM)

    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
    x = np.arange(len(metrics))
    width = 0.2
    n_models = len(metrics_df)

    for i, (_, row) in enumerate(metrics_df.iterrows()):
        values = [row[m] for m in metrics]
        offset = (i - n_models/2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=row['Model'], color=COLORS[i])

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.annotate(f'{val:.3f}',
                       xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                       xytext=(0, 3),
                       textcoords='offset points',
                       ha='center', va='bottom', fontsize=8)

    ax.set_ylabel('Score', fontsize=12)
    ax.set_xlabel('Metric', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_confusion_matrices(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_path: Path
) -> None:
    """
    Create side-by-side confusion matrices for all models.

    Args:
        models: Dictionary of trained models
        X_test: Test features
        y_test: Test labels
        output_path: Path to save figure
    """
    n_models = len(models)
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_LARGE)
    axes = axes.flatten()

    for idx, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        # Normalize for display
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   cbar=False, annot_kws={'size': 14})

        # Add percentages
        for i in range(2):
            for j in range(2):
                text = axes[idx].texts[i*2 + j]
                count = cm[i, j]
                pct = cm_normalized[i, j] * 100
                text.set_text(f'{count}\n({pct:.1f}%)')

        axes[idx].set_title(name, fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('Actual', fontsize=11)
        axes[idx].set_xlabel('Predicted', fontsize=11)
        axes[idx].set_xticklabels(['No Maint.', 'Maint.'], fontsize=10)
        axes[idx].set_yticklabels(['No Maint.', 'Maint.'], fontsize=10)

    # Hide unused subplots if any
    for idx in range(n_models, 4):
        axes[idx].axis('off')

    plt.suptitle('Confusion Matrices by Model', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_roc_curves(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_path: Path
) -> None:
    """
    Create overlaid ROC curves for all models.

    Args:
        models: Dictionary of trained models
        X_test: Test features
        y_test: Test labels
        output_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=FIGSIZE_SMALL)

    for idx, (name, model) in enumerate(models.items()):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)

        ax.plot(fpr, tpr, color=COLORS[idx], lw=2,
               label=f'{name} (AUC = {roc_auc:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Classifier')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_feature_importance(
    models: Dict[str, Any],
    feature_names: List[str],
    output_path: Path,
    top_n: int = 15
) -> pd.DataFrame:
    """
    Create horizontal bar chart of top feature importances.

    Args:
        models: Dictionary of trained models
        feature_names: List of feature names
        output_path: Path to save figure
        top_n: Number of top features to display

    Returns:
        DataFrame with feature importances
    """
    # Find best tree-based model
    tree_models = ['Random Forest', 'XGBoost', 'Gradient Boosting']
    model_name = None
    model = None

    for name in tree_models:
        if name in models:
            model_name = name
            model = models[name]
            break

    if model is None:
        print("No tree-based model found for feature importance")
        return None

    # Get feature importances
    importances = model.feature_importances_

    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=True)

    # Get readable names
    name_mapping = get_feature_importance_names()
    importance_df['display_name'] = importance_df['feature'].map(
        lambda x: name_mapping.get(x, x)
    )

    # Plot top N
    top_features = importance_df.tail(top_n)

    fig, ax = plt.subplots(figsize=FIGSIZE_SMALL)

    colors = plt.cm.Blues(np.linspace(0.3, 0.9, top_n))
    bars = ax.barh(top_features['display_name'], top_features['importance'], color=colors)

    ax.set_xlabel('Feature Importance', fontsize=12)
    ax.set_title(f'Top {top_n} Feature Importances ({model_name})', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    # Add value labels
    for bar, val in zip(bars, top_features['importance']):
        ax.annotate(f'{val:.3f}',
                   xy=(bar.get_width(), bar.get_y() + bar.get_height()/2),
                   xytext=(3, 0),
                   textcoords='offset points',
                   ha='left', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

    return importance_df


def print_classification_reports(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray
) -> None:
    """
    Print detailed classification reports for all models.

    Args:
        models: Dictionary of trained models
        X_test: Test features
        y_test: Test labels
    """
    print("\n" + "="*60)
    print("CLASSIFICATION REPORTS")
    print("="*60)

    for name, model in models.items():
        y_pred = model.predict(X_test)
        print(f"\n{name}")
        print("-"*40)
        print(classification_report(y_test, y_pred,
                                   target_names=['No Maintenance', 'Maintenance']))


def print_summary_table(metrics_df: pd.DataFrame) -> None:
    """
    Print formatted summary table.

    Args:
        metrics_df: DataFrame with model metrics
    """
    print("\n" + "="*60)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*60)
    print(metrics_df.to_string(index=False))

    best_model = metrics_df.loc[metrics_df['ROC-AUC'].idxmax(), 'Model']
    best_auc = metrics_df['ROC-AUC'].max()
    print(f"\nBest Performing Model: {best_model}")
    print(f"ROC-AUC Score: {best_auc:.4f}")

    # Calculate improvement over baseline
    baseline_auc = metrics_df.loc[
        metrics_df['Model'] == 'Logistic Regression', 'ROC-AUC'
    ].values[0]
    improvement = ((best_auc - baseline_auc) / baseline_auc) * 100
    print(f"Improvement over Logistic Regression: {improvement:.1f}%")


def main():
    """Run complete evaluation and visualization pipeline."""
    project_root = Path(__file__).parent.parent
    output_dir = project_root / 'outputs'
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading models and data...")
    models, X_train, X_test, y_train, y_test, feature_names = load_models_and_data(
        project_root
    )

    print(f"\nLoaded {len(models)} models")
    print(f"Test set size: {len(y_test):,}")
    print(f"Features: {len(feature_names)}")

    # Calculate metrics
    print("\nCalculating metrics...")
    metrics_df = calculate_all_metrics(models, X_test, y_test)

    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_model_comparison(metrics_df, output_dir / 'model_comparison.png')
    plot_confusion_matrices(models, X_test, y_test, output_dir / 'confusion_matrix.png')
    plot_roc_curves(models, X_test, y_test, output_dir / 'roc_curve.png')
    importance_df = plot_feature_importance(
        models, feature_names, output_dir / 'feature_importance.png'
    )

    # Print reports
    print_classification_reports(models, X_test, y_test)
    print_summary_table(metrics_df)

    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    print(f"Visualizations saved to: {output_dir}")

    return metrics_df, importance_df


if __name__ == '__main__':
    main()
