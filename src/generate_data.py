"""
Synthetic Fleet Data Generator for Logistics Readiness Forecasting

Generates realistic military vehicle fleet maintenance data for predictive modeling.
Data simulates vehicle-month observations with features that influence unscheduled
maintenance probability.

Author: MAJ Aaron Carpenter
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any


# Fixed random seed for reproducibility
RANDOM_SEED = 42

# Equipment type configurations with realistic characteristics
EQUIPMENT_CONFIG: Dict[str, Dict[str, Any]] = {
    'HMMWV': {'weight': 0.20, 'age_range': (36, 240), 'miles_mu': 6.5, 'miles_sigma': 0.6},
    'LMTV': {'weight': 0.15, 'age_range': (24, 200), 'miles_mu': 6.8, 'miles_sigma': 0.5},
    'FMTV': {'weight': 0.12, 'age_range': (24, 180), 'miles_mu': 6.7, 'miles_sigma': 0.5},
    'HEMTT': {'weight': 0.10, 'age_range': (36, 220), 'miles_mu': 6.3, 'miles_sigma': 0.6},
    'PLS': {'weight': 0.08, 'age_range': (36, 200), 'miles_mu': 6.2, 'miles_sigma': 0.6},
    'M1A2': {'weight': 0.08, 'age_range': (60, 240), 'miles_mu': 5.5, 'miles_sigma': 0.7},
    'Bradley': {'weight': 0.08, 'age_range': (48, 220), 'miles_mu': 5.8, 'miles_sigma': 0.6},
    'Stryker': {'weight': 0.07, 'age_range': (12, 120), 'miles_mu': 6.4, 'miles_sigma': 0.5},
    'MRAP': {'weight': 0.07, 'age_range': (12, 144), 'miles_mu': 6.0, 'miles_sigma': 0.6},
    'Paladin': {'weight': 0.05, 'age_range': (60, 240), 'miles_mu': 5.2, 'miles_sigma': 0.7},
}

# Theater configurations
THEATER_CONFIG: Dict[str, Dict[str, float]] = {
    'CONUS': {'weight': 0.45, 'maintenance_modifier': 0.0},
    'EUCOM': {'weight': 0.25, 'maintenance_modifier': 0.15},
    'CENTCOM': {'weight': 0.18, 'maintenance_modifier': 0.20},
    'INDOPACOM': {'weight': 0.12, 'maintenance_modifier': 0.10},
}

# Season configurations
SEASON_CONFIG: Dict[str, Dict[str, float]] = {
    'winter': {'weight': 0.25, 'maintenance_modifier': 0.12},
    'spring': {'weight': 0.25, 'maintenance_modifier': 0.0},
    'summer': {'weight': 0.25, 'maintenance_modifier': 0.05},
    'fall': {'weight': 0.25, 'maintenance_modifier': 0.0},
}


def generate_vehicle_ids(n_vehicles: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate unique vehicle identification numbers.

    Args:
        n_vehicles: Number of unique vehicles to generate
        rng: NumPy random generator instance

    Returns:
        Array of unique vehicle ID strings
    """
    prefixes = ['USA', 'HQ', 'LOG', 'CAV', 'INF', 'ARM', 'FSC', 'BSB']
    vehicle_ids = []

    for i in range(n_vehicles):
        prefix = rng.choice(prefixes)
        number = rng.integers(10000, 99999)
        vehicle_ids.append(f"{prefix}-{number}")

    return np.array(vehicle_ids)


def assign_equipment_types(
    n_records: int,
    rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Assign equipment types and type-specific characteristics.

    Args:
        n_records: Number of records to generate
        rng: NumPy random generator instance

    Returns:
        Tuple of (equipment_types, age_months, base_miles) arrays
    """
    equipment_types = list(EQUIPMENT_CONFIG.keys())
    weights = [EQUIPMENT_CONFIG[eq]['weight'] for eq in equipment_types]

    assigned_types = rng.choice(equipment_types, size=n_records, p=weights)

    age_months = np.zeros(n_records, dtype=int)
    base_miles = np.zeros(n_records)

    for eq_type in equipment_types:
        mask = assigned_types == eq_type
        config = EQUIPMENT_CONFIG[eq_type]

        # Age follows beta distribution scaled to type-specific range
        age_min, age_max = config['age_range']
        age_beta = rng.beta(2, 3, size=mask.sum())  # Skewed toward newer
        age_months[mask] = (age_min + age_beta * (age_max - age_min)).astype(int)

        # Miles follow log-normal distribution
        base_miles[mask] = rng.lognormal(
            mean=config['miles_mu'],
            sigma=config['miles_sigma'],
            size=mask.sum()
        )

    return assigned_types, age_months, base_miles


def generate_usage_metrics(
    n_records: int,
    base_miles: np.ndarray,
    rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate correlated usage metrics (miles and hours).

    Args:
        n_records: Number of records
        base_miles: Base miles from equipment type distribution
        rng: NumPy random generator instance

    Returns:
        Tuple of (miles_last_30, hours_last_30) arrays
    """
    # Miles with some additional noise
    miles_last_30 = np.clip(base_miles + rng.normal(0, 100, n_records), 50, 5000)

    # Hours correlated with miles (roughly 15-25 mph average operational speed)
    avg_speed = rng.uniform(15, 25, n_records)
    hours_last_30 = miles_last_30 / avg_speed
    hours_last_30 += rng.normal(0, 5, n_records)  # Add noise for idling, etc.
    hours_last_30 = np.clip(hours_last_30, 5, 300)

    return np.round(miles_last_30, 1), np.round(hours_last_30, 1)


def generate_maintenance_history(
    n_records: int,
    age_months: np.ndarray,
    rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate maintenance history features.

    Args:
        n_records: Number of records
        age_months: Vehicle age in months
        rng: NumPy random generator instance

    Returns:
        Tuple of (months_since_last_service, cumulative_faults_12mo) arrays
    """
    # Months since last service - exponential distribution truncated at 18
    months_since_last_service = rng.exponential(scale=3.5, size=n_records)
    months_since_last_service = np.clip(months_since_last_service, 0, 18).astype(int)

    # Cumulative faults - Poisson with rate dependent on age
    fault_rate = 0.5 + (age_months / 120) * 2  # Older vehicles have more faults
    cumulative_faults_12mo = rng.poisson(lam=fault_rate)
    cumulative_faults_12mo = np.clip(cumulative_faults_12mo, 0, 15)

    return months_since_last_service, cumulative_faults_12mo


def generate_organizational_features(
    n_records: int,
    rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate unit and organizational-level features.

    Args:
        n_records: Number of records
        rng: NumPy random generator instance

    Returns:
        Tuple of (theater, season, maintenance_backlog_hours,
                  crew_experience_score, supply_availability_rate) arrays
    """
    # Theater assignment
    theaters = list(THEATER_CONFIG.keys())
    theater_weights = [THEATER_CONFIG[t]['weight'] for t in theaters]
    theater = rng.choice(theaters, size=n_records, p=theater_weights)

    # Season assignment
    seasons = list(SEASON_CONFIG.keys())
    season_weights = [SEASON_CONFIG[s]['weight'] for s in seasons]
    season = rng.choice(seasons, size=n_records, p=season_weights)

    # Maintenance backlog hours - varies by theater
    maintenance_backlog_hours = np.zeros(n_records)
    for t in theaters:
        mask = theater == t
        base_backlog = 50 if t == 'CONUS' else 80
        maintenance_backlog_hours[mask] = rng.normal(
            loc=base_backlog,
            scale=30,
            size=mask.sum()
        )
    maintenance_backlog_hours = np.clip(maintenance_backlog_hours, 0, 200)

    # Crew experience score (1-10 scale)
    crew_experience_score = rng.beta(5, 3, size=n_records) * 9 + 1
    crew_experience_score = np.round(crew_experience_score, 1)

    # Supply availability rate (0.60-0.99)
    supply_availability_rate = rng.beta(8, 2, size=n_records) * 0.39 + 0.60
    supply_availability_rate = np.round(supply_availability_rate, 3)

    return (theater, season, np.round(maintenance_backlog_hours, 1),
            crew_experience_score, supply_availability_rate)


def calculate_maintenance_probability(
    age_months: np.ndarray,
    miles_last_30: np.ndarray,
    hours_last_30: np.ndarray,
    months_since_last_service: np.ndarray,
    cumulative_faults_12mo: np.ndarray,
    theater: np.ndarray,
    season: np.ndarray,
    maintenance_backlog_hours: np.ndarray,
    crew_experience_score: np.ndarray,
    supply_availability_rate: np.ndarray,
) -> np.ndarray:
    """
    Calculate probability of unscheduled maintenance using logistic function.

    Uses non-linear transformations to ensure tree-based models outperform
    logistic regression.

    Args:
        All feature arrays

    Returns:
        Array of maintenance probabilities
    """
    # Start with base log-odds
    log_odds = -2.5

    # Age effect (non-linear - accelerates after 120 months)
    age_effect = np.where(
        age_months < 120,
        age_months * 0.008,
        0.96 + (age_months - 120) * 0.015
    )
    log_odds += age_effect

    # Miles effect (log transformation for non-linearity)
    miles_effect = np.log1p(miles_last_30 / 500) * 0.3
    log_odds += miles_effect

    # Hours effect (interaction with miles creates non-linearity)
    hours_effect = np.log1p(hours_last_30 / 50) * 0.2
    log_odds += hours_effect

    # Months since last service (KEY DRIVER - exponential effect)
    service_effect = np.where(
        months_since_last_service <= 3,
        months_since_last_service * 0.05,
        np.where(
            months_since_last_service <= 6,
            0.15 + (months_since_last_service - 3) * 0.15,
            0.60 + (months_since_last_service - 6) * 0.25
        )
    )
    log_odds += service_effect

    # Cumulative faults effect (square root for diminishing returns)
    fault_effect = np.sqrt(cumulative_faults_12mo) * 0.25
    log_odds += fault_effect

    # Theater effects
    for t, config in THEATER_CONFIG.items():
        log_odds += np.where(theater == t, config['maintenance_modifier'], 0)

    # Season effects
    for s, config in SEASON_CONFIG.items():
        log_odds += np.where(season == s, config['maintenance_modifier'], 0)

    # Winter + EUCOM interaction
    winter_eucom = (season == 'winter') & (theater == 'EUCOM')
    log_odds += np.where(winter_eucom, 0.15, 0)

    # Maintenance backlog effect (threshold effect)
    backlog_effect = np.where(
        maintenance_backlog_hours < 80,
        maintenance_backlog_hours * 0.002,
        0.16 + (maintenance_backlog_hours - 80) * 0.005
    )
    log_odds += backlog_effect

    # Crew experience effect (protective, non-linear)
    experience_effect = -np.log(crew_experience_score) * 0.15
    log_odds += experience_effect

    # Supply availability effect (threshold at 0.85)
    supply_effect = np.where(
        supply_availability_rate >= 0.85,
        -(supply_availability_rate - 0.60) * 0.8,
        -(supply_availability_rate - 0.60) * 0.4
    )
    log_odds += supply_effect

    # Convert to probability
    probability = 1 / (1 + np.exp(-log_odds))

    return probability


def generate_synthetic_fleet_data(
    n_records: int = 15000,
    n_vehicles: int = 500,
    random_seed: int = RANDOM_SEED,
    output_path: Path = None
) -> pd.DataFrame:
    """
    Generate complete synthetic fleet maintenance dataset.

    Args:
        n_records: Total number of vehicle-month observations
        n_vehicles: Number of unique vehicles
        random_seed: Seed for reproducibility
        output_path: Optional path to save CSV

    Returns:
        DataFrame with all features and target variable
    """
    rng = np.random.default_rng(random_seed)

    print(f"Generating {n_records:,} synthetic fleet maintenance records...")

    # Generate vehicle IDs and assign to records
    vehicle_ids = generate_vehicle_ids(n_vehicles, rng)
    record_vehicle_ids = rng.choice(vehicle_ids, size=n_records)

    # Generate equipment types and characteristics
    equipment_type, age_months, base_miles = assign_equipment_types(n_records, rng)

    # Generate usage metrics
    miles_last_30, hours_last_30 = generate_usage_metrics(n_records, base_miles, rng)

    # Generate maintenance history
    months_since_last_service, cumulative_faults_12mo = generate_maintenance_history(
        n_records, age_months, rng
    )

    # Generate organizational features
    (theater, season, maintenance_backlog_hours,
     crew_experience_score, supply_availability_rate) = generate_organizational_features(
        n_records, rng
    )

    # Calculate maintenance probability
    maintenance_prob = calculate_maintenance_probability(
        age_months, miles_last_30, hours_last_30,
        months_since_last_service, cumulative_faults_12mo,
        theater, season, maintenance_backlog_hours,
        crew_experience_score, supply_availability_rate
    )

    # Generate binary target
    unscheduled_maintenance = (rng.random(n_records) < maintenance_prob).astype(int)

    # Create DataFrame
    df = pd.DataFrame({
        'vehicle_id': record_vehicle_ids,
        'equipment_type': equipment_type,
        'age_months': age_months,
        'miles_last_30': miles_last_30,
        'hours_last_30': hours_last_30,
        'months_since_last_service': months_since_last_service,
        'cumulative_faults_12mo': cumulative_faults_12mo,
        'theater': theater,
        'season': season,
        'maintenance_backlog_hours': maintenance_backlog_hours,
        'crew_experience_score': crew_experience_score,
        'supply_availability_rate': supply_availability_rate,
        'unscheduled_maintenance': unscheduled_maintenance,
    })

    # Report statistics
    positive_rate = df['unscheduled_maintenance'].mean() * 100
    print(f"Generated dataset with {positive_rate:.1f}% positive class rate")
    print(f"Unique vehicles: {df['vehicle_id'].nunique()}")
    print(f"Equipment type distribution:")
    print(df['equipment_type'].value_counts(normalize=True).round(3))

    # Save if path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"\nData saved to: {output_path}")

    return df


def main():
    """Generate and save synthetic fleet data."""
    project_root = Path(__file__).parent.parent
    output_path = project_root / 'data' / 'synthetic_fleet_data.csv'

    df = generate_synthetic_fleet_data(
        n_records=15000,
        n_vehicles=500,
        output_path=output_path
    )

    print("\nDataset shape:", df.shape)
    print("\nFeature summary:")
    print(df.describe().round(2))

    return df


if __name__ == '__main__':
    main()
