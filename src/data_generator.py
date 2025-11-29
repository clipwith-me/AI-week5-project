"""
Hospital Readmission Prediction - Synthetic Data Generator

This module generates synthetic patient data for the hospital readmission prediction model.
In a real-world scenario, this would be replaced with actual EHR data extraction.

Author: AI Development Workflow Assignment
Date: November 2025
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)


def generate_patient_data(n_patients=5000):
    """
    Generate synthetic patient data for readmission prediction.

    This simulates data that would come from:
    - Electronic Health Records (EHR)
    - Patient demographics
    - Administrative systems

    Args:
        n_patients (int): Number of patient records to generate

    Returns:
        pd.DataFrame: Synthetic patient dataset with features and readmission outcomes
    """

    print(f"Generating synthetic data for {n_patients} patients...")

    # Initialize data dictionary
    data = {}

    # ========== DEMOGRAPHIC FEATURES ==========

    # Age: Higher age correlates with readmission risk
    # Distribution: Normal with mean 65 (typical hospital population), std 15
    data['age'] = np.clip(np.random.normal(65, 15, n_patients), 18, 95).astype(int)

    # Gender: Binary (0=Female, 1=Male)
    data['gender'] = np.random.choice([0, 1], n_patients, p=[0.52, 0.48])

    # Race/Ethnicity: Categorical (for fairness monitoring, not for prediction)
    # Distribution approximates US demographics
    data['race'] = np.random.choice(
        ['White', 'Black', 'Hispanic', 'Asian', 'Other'],
        n_patients,
        p=[0.60, 0.13, 0.18, 0.06, 0.03]
    )

    # Insurance Type: Medicare, Medicaid, Private, Uninsured
    # Age-dependent: Medicare more common in 65+
    insurance_probs = np.where(
        data['age'] >= 65,
        [[0.70, 0.10, 0.15, 0.05]],  # 65+: mostly Medicare
        [[0.10, 0.20, 0.60, 0.10]]   # <65: mostly Private
    )[0]
    data['insurance_type'] = [
        np.random.choice(['Medicare', 'Medicaid', 'Private', 'Uninsured'], p=probs)
        for probs in insurance_probs
    ]

    # ========== CLINICAL FEATURES ==========

    # Number of Comorbidities (0-10): Strong predictor of readmission
    # Higher in older patients
    comorbidity_mean = (data['age'] - 18) / 10  # Age-dependent mean
    data['num_comorbidities'] = np.clip(
        np.random.poisson(comorbidity_mean, n_patients), 0, 10
    )

    # Chronic Conditions (binary indicators)
    # Probabilities increase with age and comorbidities
    base_chronic_prob = (data['age'] / 100) * (1 + data['num_comorbidities'] / 10)

    data['has_diabetes'] = (np.random.random(n_patients) < base_chronic_prob * 0.3).astype(int)
    data['has_heart_failure'] = (np.random.random(n_patients) < base_chronic_prob * 0.25).astype(int)
    data['has_copd'] = (np.random.random(n_patients) < base_chronic_prob * 0.2).astype(int)
    data['has_kidney_disease'] = (np.random.random(n_patients) < base_chronic_prob * 0.15).astype(int)

    # Charlson Comorbidity Index (0-20): Validated risk score
    # Higher values indicate greater disease burden
    data['charlson_index'] = np.clip(
        data['num_comorbidities'] +
        data['has_diabetes'] * 2 +
        data['has_heart_failure'] * 3 +
        data['has_copd'] * 2 +
        data['has_kidney_disease'] * 3 +
        np.random.randint(-2, 3, n_patients),  # Random variation
        0, 20
    )

    # Number of Medications at Discharge (Polypharmacy indicator)
    # Correlated with comorbidities
    data['num_medications'] = np.clip(
        np.random.poisson(data['num_comorbidities'] * 1.5 + 2, n_patients), 0, 25
    )

    # Prior Admissions in Past Year (0-10): Strong predictor
    # Exponential distribution: most have 0-2, some have many
    data['prior_admissions_1year'] = np.clip(
        np.random.exponential(1.5, n_patients).astype(int), 0, 10
    )

    # ========== ADMINISTRATIVE FEATURES ==========

    # Length of Stay (days): 1-30 days
    # Longer stays often indicate complexity
    # Log-normal distribution: most stays are short, some are long
    data['length_of_stay'] = np.clip(
        np.random.lognormal(1.5, 0.8, n_patients).astype(int), 1, 30
    )

    # Admission Type: Emergency vs. Elective
    # Emergency admissions have higher readmission risk
    emergency_prob = 0.6 + (data['num_comorbidities'] / 50)  # More comorbidities → more emergencies
    data['admission_type'] = (np.random.random(n_patients) < emergency_prob).astype(int)  # 1=Emergency, 0=Elective

    # Admission Source: ED, Transfer, Direct
    data['admission_source'] = np.random.choice(
        ['Emergency_Dept', 'Transfer', 'Direct_Admission'],
        n_patients,
        p=[0.55, 0.25, 0.20]
    )

    # Discharge Destination: Home, Skilled Nursing Facility (SNF), Rehab
    # Depends on age and complexity
    discharge_probs = []
    for age, los in zip(data['age'], data['length_of_stay']):
        if age >= 75 or los > 14:
            probs = [0.50, 0.30, 0.20]  # Older/complex → more likely SNF/Rehab
        elif age >= 65:
            probs = [0.70, 0.20, 0.10]
        else:
            probs = [0.85, 0.10, 0.05]  # Younger → mostly home
        discharge_probs.append(probs)

    data['discharge_destination'] = [
        np.random.choice(['Home', 'SNF', 'Rehab'], p=probs)
        for probs in discharge_probs
    ]

    # Day of Week Discharged: Weekend discharges have higher readmission risk
    # (Less care coordination available)
    data['discharge_day_of_week'] = np.random.choice(
        ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'],
        n_patients,
        p=[0.18, 0.18, 0.18, 0.18, 0.18, 0.05, 0.05]  # Fewer weekend discharges
    )

    # ========== SOCIAL DETERMINANTS OF HEALTH ==========

    # Lives Alone: Binary (0=No, 1=Yes)
    # More common in elderly, increases readmission risk
    lives_alone_prob = np.where(data['age'] >= 70, 0.35, 0.15)
    data['lives_alone'] = (np.random.random(n_patients) < lives_alone_prob).astype(int)

    # Transportation Access: Binary (0=No reliable transport, 1=Has transport)
    # Lack of transport → missed follow-ups → readmissions
    transport_prob = np.where(data['insurance_type'] == 'Uninsured', 0.50, 0.85)
    data['has_transportation'] = (np.random.random(n_patients) < transport_prob).astype(int)

    # Follow-up Appointment Scheduled: Binary
    # Proper discharge planning reduces readmissions
    # Less likely for weekend discharges
    followup_prob = np.where(
        np.isin(data['discharge_day_of_week'], ['Saturday', 'Sunday']),
        0.60,  # Weekend: lower follow-up scheduling
        0.85   # Weekday: higher follow-up scheduling
    )
    data['followup_scheduled'] = (np.random.random(n_patients) < followup_prob).astype(int)

    # ========== TARGET VARIABLE: 30-DAY READMISSION ==========

    # Calculate readmission probability based on risk factors
    # This simulates real-world causal relationships

    readmission_prob = 0.05  # Base rate

    # Age effect: Increases linearly with age
    readmission_prob += (data['age'] - 18) / 200

    # Comorbidity effect: Strong predictor
    readmission_prob += data['charlson_index'] / 30

    # Chronic conditions (multiplicative effects)
    readmission_prob += data['has_heart_failure'] * 0.10
    readmission_prob += data['has_copd'] * 0.07
    readmission_prob += data['has_kidney_disease'] * 0.08
    readmission_prob += data['has_diabetes'] * 0.05

    # Polypharmacy
    readmission_prob += (data['num_medications'] > 10) * 0.06

    # Prior admissions (very strong predictor)
    readmission_prob += data['prior_admissions_1year'] * 0.08

    # Length of stay (U-shaped: very short and very long both risky)
    readmission_prob += ((data['length_of_stay'] < 2) | (data['length_of_stay'] > 14)) * 0.05

    # Emergency admission
    readmission_prob += data['admission_type'] * 0.04

    # Discharge destination (SNF/Rehab indicate complexity)
    discharge_risk = {'Home': 0, 'SNF': 0.06, 'Rehab': 0.04}
    readmission_prob += np.array([discharge_risk[dest] for dest in data['discharge_destination']])

    # Weekend discharge
    readmission_prob += np.isin(data['discharge_day_of_week'], ['Saturday', 'Sunday']) * 0.05

    # Social determinants
    readmission_prob += data['lives_alone'] * 0.06
    readmission_prob += (1 - data['has_transportation']) * 0.07
    readmission_prob += (1 - data['followup_scheduled']) * 0.10

    # Clip to valid probability range
    readmission_prob = np.clip(readmission_prob, 0.0, 0.9)

    # Generate binary outcome
    data['readmitted_30day'] = (np.random.random(n_patients) < readmission_prob).astype(int)

    # Create DataFrame
    df = pd.DataFrame(data)

    # Add Patient ID
    df.insert(0, 'patient_id', [f'PAT_{i:06d}' for i in range(n_patients)])

    # Add Discharge Date (for temporal analysis)
    start_date = datetime(2023, 1, 1)
    df['discharge_date'] = [
        start_date + timedelta(days=random.randint(0, 730))  # 2 years of data
        for _ in range(n_patients)
    ]

    print(f"✓ Generated {len(df)} patient records")
    print(f"✓ Readmission rate: {df['readmitted_30day'].mean():.1%}")
    print(f"✓ Feature count: {len(df.columns) - 1}")  # Exclude patient_id

    return df


def add_missing_data(df, missing_rate=0.10):
    """
    Introduce realistic missing data patterns to simulate real EHR data.

    Args:
        df (pd.DataFrame): Complete patient dataset
        missing_rate (float): Proportion of values to make missing (0.0 to 1.0)

    Returns:
        pd.DataFrame: Dataset with missing values
    """

    print(f"\nIntroducing missing data (target rate: {missing_rate:.1%})...")

    df_missing = df.copy()

    # Features that may have missing data in real EHRs
    # (Demographics and administrative data are usually complete)
    features_with_missing = [
        'num_comorbidities',
        'has_diabetes',
        'has_heart_failure',
        'has_copd',
        'has_kidney_disease',
        'charlson_index',
        'lives_alone',
        'has_transportation'
    ]

    for feature in features_with_missing:
        # Random missing (MCAR: Missing Completely at Random)
        missing_mask = np.random.random(len(df)) < missing_rate
        df_missing.loc[missing_mask, feature] = np.nan

        missing_count = missing_mask.sum()
        print(f"  • {feature}: {missing_count} missing ({missing_count/len(df):.1%})")

    print(f"✓ Missing data introduced")

    return df_missing


if __name__ == "__main__":
    """
    Main execution: Generate synthetic dataset and save to CSV.
    """

    print("=" * 70)
    print("HOSPITAL READMISSION PREDICTION - DATA GENERATION")
    print("=" * 70)

    # Generate complete dataset
    df_complete = generate_patient_data(n_patients=5000)

    # Introduce missing data to simulate real-world scenario
    df_with_missing = add_missing_data(df_complete, missing_rate=0.08)

    # Save datasets
    output_dir = '../data'

    # Save complete data (for comparison)
    complete_path = f'{output_dir}/patient_data_complete.csv'
    df_complete.to_csv(complete_path, index=False)
    print(f"\n✓ Saved complete dataset: {complete_path}")

    # Save data with missing values (for preprocessing practice)
    missing_path = f'{output_dir}/patient_data_with_missing.csv'
    df_with_missing.to_csv(missing_path, index=False)
    print(f"✓ Saved dataset with missing data: {missing_path}")

    # Display summary statistics
    print("\n" + "=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)
    print(df_with_missing.describe())

    print("\n" + "=" * 70)
    print("CLASS DISTRIBUTION")
    print("=" * 70)
    print(df_with_missing['readmitted_30day'].value_counts())
    print(f"\nReadmission Rate: {df_with_missing['readmitted_30day'].mean():.2%}")

    print("\n✓ Data generation complete!")
