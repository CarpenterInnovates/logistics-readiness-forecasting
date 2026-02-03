"""
Feature Engineering for Logistics Readiness Forecasting

Creates derived features, handles encoding, and prepares data for modeling.
Includes train/test splitting with stratification.

Author: MAJ Aaron Carpenter
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib


# Configuration
RANDOM_SEED = 42
TEST_SIZE = 0.20

# Feature definitions
CATEGORICAL_FEATURES = ['equipment_type', 'theater', 'season']
NUMERIC_FEATURES = [
    'age_months', 'miles_last_30', 'hours_last_30',
    'months_since_last_service', 'cumulative_faults_12mo',
    'maintenance_backlog_hours', 'crew_experience_score',
    'supply_availability_rate'
]
DERIVED_FEATURES = [
    'miles_per_hour', 'age_service_interaction', 'overdue_flag',
    'high_usage_flag', 'fault_rate', 'readiness_risk_score'
]
TARGET = 'unscheduled_maintenance'
ID_COLUMN = 'vehicle_id'


def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features from raw data.

    Args:
        df: Raw DataFrame with original features

    Returns:
        DataFrame with additional derived features
    """
    df = df.copy()

    # Miles per hour - usage intensity ratio
    df['miles_per_hour'] = df['miles_last_30'] / df['hours_last_30'].replace(0, np.nan)
    df['miles_per_hour'] = df['miles_per_hour'].fillna(df['miles_per_hour'].median())

    # Age-service interaction - captures compounding risk
    df['age_service_interaction'] = df['age_months'] * df['months_since_last_service']

    # Overdue flag - binary indicator for service overdue
    df['overdue_flag'] = (df['months_since_last_service'] > 6).astype(int)

    # High usage flag - based on 75th percentile by equipment type
    df['high_usage_flag'] = 0
    for eq_type in df['equipment_type'].unique():
        mask = df['equipment_type'] == eq_type
        threshold = df.loc[mask, 'miles_last_30'].quantile(0.75)
        df.loc[mask & (df['miles_last_30'] > threshold), 'high_usage_flag'] = 1

    # Fault rate - normalized by age
    df['fault_rate'] = df['cumulative_faults_12mo'] / df['age_months'].replace(0, 1)

    # Readiness risk score - composite metric
    # Normalize components to 0-1 scale
    supply_risk = 1 - df['supply_availability_rate']  # Invert so higher = more risk
    backlog_risk = df['maintenance_backlog_hours'] / df['maintenance_backlog_hours'].max()
    service_risk = df['months_since_last_service'] / 18  # Max is 18 months

    # Weighted combination
    df['readiness_risk_score'] = (
        0.35 * service_risk +
        0.35 * supply_risk +
        0.30 * backlog_risk
    )

    return df


def get_feature_names(
    preprocessor: ColumnTransformer,
    numeric_features: List[str],
    categorical_features: List[str]
) -> List[str]:
    """
    Extract feature names from fitted ColumnTransformer.

    Args:
        preprocessor: Fitted ColumnTransformer
        numeric_features: List of numeric feature names
        categorical_features: List of categorical feature names

    Returns:
        List of all feature names after transformation
    """
    # Get one-hot encoded feature names
    ohe = preprocessor.named_transformers_['cat']
    cat_features = ohe.get_feature_names_out(categorical_features).tolist()

    # Numeric features keep their names
    all_features = numeric_features + cat_features

    return all_features


def create_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str]
) -> ColumnTransformer:
    """
    Create preprocessing pipeline with scaling and encoding.

    Args:
        numeric_features: List of numeric feature column names
        categorical_features: List of categorical feature column names

    Returns:
        Configured ColumnTransformer
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
        ],
        remainder='drop'
    )

    return preprocessor


def prepare_features(
    df: pd.DataFrame,
    fit_preprocessor: bool = True,
    preprocessor: Optional[ColumnTransformer] = None
) -> Tuple[np.ndarray, np.ndarray, ColumnTransformer, List[str]]:
    """
    Prepare features for modeling.

    Args:
        df: DataFrame with raw and derived features
        fit_preprocessor: Whether to fit the preprocessor
        preprocessor: Pre-fitted preprocessor (required if fit_preprocessor=False)

    Returns:
        Tuple of (X, y, preprocessor, feature_names)
    """
    # Add derived features
    df = create_derived_features(df)

    # Define all features to use
    all_numeric = NUMERIC_FEATURES + [f for f in DERIVED_FEATURES if f != 'overdue_flag' and f != 'high_usage_flag']
    all_categorical = CATEGORICAL_FEATURES

    # Binary derived features treated as numeric
    binary_derived = ['overdue_flag', 'high_usage_flag']
    all_numeric = all_numeric + binary_derived

    # Extract target
    y = df[TARGET].values

    # Create or use preprocessor
    if fit_preprocessor:
        preprocessor = create_preprocessor(all_numeric, all_categorical)
        X = preprocessor.fit_transform(df)
    else:
        if preprocessor is None:
            raise ValueError("preprocessor must be provided when fit_preprocessor=False")
        X = preprocessor.transform(df)

    # Get feature names
    feature_names = get_feature_names(preprocessor, all_numeric, all_categorical)

    return X, y, preprocessor, feature_names


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and test sets with stratification.

    Args:
        X: Feature matrix
        y: Target array
        test_size: Proportion for test set
        random_state: Random seed

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def load_and_prepare_data(
    data_path: Path,
    save_preprocessor: bool = True,
    output_dir: Optional[Path] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ColumnTransformer, List[str], pd.DataFrame]:
    """
    Complete data loading and preparation pipeline.

    Args:
        data_path: Path to raw CSV data
        save_preprocessor: Whether to save fitted preprocessor
        output_dir: Directory for saving preprocessor

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, preprocessor, feature_names, raw_df)
    """
    print(f"Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df):,} records")

    # Prepare features
    print("\nEngineering features...")
    X, y, preprocessor, feature_names = prepare_features(df, fit_preprocessor=True)
    print(f"Total features after engineering: {len(feature_names)}")

    # Split data
    print(f"\nSplitting data (test size: {TEST_SIZE*100:.0f}%)...")
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Training set: {len(y_train):,} samples")
    print(f"Test set: {len(y_test):,} samples")
    print(f"Training positive rate: {y_train.mean()*100:.1f}%")
    print(f"Test positive rate: {y_test.mean()*100:.1f}%")

    # Save preprocessor
    if save_preprocessor and output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        preprocessor_path = output_dir / 'preprocessor.joblib'
        joblib.dump(preprocessor, preprocessor_path)
        print(f"\nPreprocessor saved to: {preprocessor_path}")

        # Also save feature names
        feature_names_path = output_dir / 'feature_names.joblib'
        joblib.dump(feature_names, feature_names_path)
        print(f"Feature names saved to: {feature_names_path}")

    return X_train, X_test, y_train, y_test, preprocessor, feature_names, df


def get_feature_importance_names() -> List[str]:
    """
    Get human-readable feature names for display.

    Returns:
        List of feature name mappings
    """
    return {
        'age_months': 'Vehicle Age (Months)',
        'miles_last_30': 'Miles Last 30 Days',
        'hours_last_30': 'Hours Last 30 Days',
        'months_since_last_service': 'Months Since Last Service',
        'cumulative_faults_12mo': 'Faults (12 Month)',
        'maintenance_backlog_hours': 'Maintenance Backlog (Hours)',
        'crew_experience_score': 'Crew Experience Score',
        'supply_availability_rate': 'Supply Availability Rate',
        'miles_per_hour': 'Usage Intensity (MPH)',
        'age_service_interaction': 'Age x Service Interaction',
        'overdue_flag': 'Service Overdue Flag',
        'high_usage_flag': 'High Usage Flag',
        'fault_rate': 'Fault Rate',
        'readiness_risk_score': 'Readiness Risk Score',
        'equipment_type_FMTV': 'Equipment: FMTV',
        'equipment_type_HEMTT': 'Equipment: HEMTT',
        'equipment_type_HMMWV': 'Equipment: HMMWV',
        'equipment_type_LMTV': 'Equipment: LMTV',
        'equipment_type_M1A2': 'Equipment: M1A2',
        'equipment_type_MRAP': 'Equipment: MRAP',
        'equipment_type_PLS': 'Equipment: PLS',
        'equipment_type_Paladin': 'Equipment: Paladin',
        'equipment_type_Stryker': 'Equipment: Stryker',
        'theater_CENTCOM': 'Theater: CENTCOM',
        'theater_CONUS': 'Theater: CONUS',
        'theater_EUCOM': 'Theater: EUCOM',
        'theater_INDOPACOM': 'Theater: INDOPACOM',
        'season_spring': 'Season: Spring',
        'season_summer': 'Season: Summer',
        'season_winter': 'Season: Winter',
    }


def main():
    """Run feature engineering pipeline."""
    project_root = Path(__file__).parent.parent
    data_path = project_root / 'data' / 'synthetic_fleet_data.csv'
    output_dir = project_root / 'models'

    X_train, X_test, y_train, y_test, preprocessor, feature_names, df = load_and_prepare_data(
        data_path=data_path,
        save_preprocessor=True,
        output_dir=output_dir
    )

    print("\n" + "="*50)
    print("Feature Engineering Complete")
    print("="*50)
    print(f"\nFeature names ({len(feature_names)} total):")
    for i, name in enumerate(feature_names, 1):
        print(f"  {i:2d}. {name}")

    return X_train, X_test, y_train, y_test, preprocessor, feature_names


if __name__ == '__main__':
    main()
