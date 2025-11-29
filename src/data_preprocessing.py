"""
Hospital Readmission Prediction - Data Preprocessing Pipeline

This module implements comprehensive data preprocessing including:
- Missing data handling
- Feature engineering
- Encoding categorical variables
- Feature scaling
- Train/validation/test splitting

Author: AI Development Workflow Assignment
Date: November 2025
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for hospital readmission prediction.

    This class handles all preprocessing steps required to transform raw patient data
    into model-ready features while preventing data leakage.
    """

    def __init__(self):
        """Initialize preprocessing components."""
        self.numeric_imputer = None
        self.categorical_imputer = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_names = None
        self.is_fitted = False

    def handle_missing_data(self, df, strategy='median'):
        """
        Handle missing values in numeric and categorical features.

        Args:
            df (pd.DataFrame): Input dataframe with missing values
            strategy (str): Imputation strategy ('mean', 'median', 'mode')

        Returns:
            pd.DataFrame: Dataframe with imputed values
        """

        print("\n" + "=" * 70)
        print("STEP 1: HANDLING MISSING DATA")
        print("=" * 70)

        df_imputed = df.copy()

        # Identify numeric and categorical columns
        numeric_cols = df_imputed.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df_imputed.select_dtypes(include=['object']).columns.tolist()

        # Remove non-feature columns from imputation
        exclude_cols = ['patient_id', 'discharge_date', 'readmitted_30day']
        numeric_cols = [col for col in numeric_cols if col not in exclude_cols]
        categorical_cols = [col for col in categorical_cols if col not in exclude_cols]

        # Report missing data before imputation
        print("\nMissing Data Summary (Before Imputation):")
        missing_summary = df_imputed[numeric_cols + categorical_cols].isnull().sum()
        missing_summary = missing_summary[missing_summary > 0]
        if len(missing_summary) > 0:
            for col, count in missing_summary.items():
                pct = (count / len(df_imputed)) * 100
                print(f"  • {col}: {count} ({pct:.1f}%)")
        else:
            print("  • No missing values detected")

        # Impute numeric features
        if len(numeric_cols) > 0:
            if not self.is_fitted:
                # Fit imputer on training data
                self.numeric_imputer = SimpleImputer(strategy=strategy)
                df_imputed[numeric_cols] = self.numeric_imputer.fit_transform(df_imputed[numeric_cols])
            else:
                # Transform using fitted imputer
                df_imputed[numeric_cols] = self.numeric_imputer.transform(df_imputed[numeric_cols])

            print(f"\n✓ Imputed {len(numeric_cols)} numeric features using {strategy} strategy")

        # Impute categorical features
        if len(categorical_cols) > 0:
            if not self.is_fitted:
                # Fit imputer on training data
                self.categorical_imputer = SimpleImputer(strategy='most_frequent')
                df_imputed[categorical_cols] = self.categorical_imputer.fit_transform(
                    df_imputed[categorical_cols]
                )
            else:
                # Transform using fitted imputer
                df_imputed[categorical_cols] = self.categorical_imputer.transform(
                    df_imputed[categorical_cols]
                )

            print(f"✓ Imputed {len(categorical_cols)} categorical features using mode strategy")

        return df_imputed

    def feature_engineering(self, df):
        """
        Create derived features to improve model performance.

        Args:
            df (pd.DataFrame): Input dataframe

        Returns:
            pd.DataFrame: Dataframe with engineered features
        """

        print("\n" + "=" * 70)
        print("STEP 2: FEATURE ENGINEERING")
        print("=" * 70)

        df_engineered = df.copy()

        # ========== INTERACTION FEATURES ==========

        # Age × Comorbidity interaction (elderly with multiple conditions at high risk)
        df_engineered['age_comorbidity_interaction'] = (
            df_engineered['age'] * df_engineered['num_comorbidities']
        )
        print("✓ Created age × comorbidity interaction")

        # LOS × Emergency admission (emergency with long stay indicates complexity)
        df_engineered['los_emergency_interaction'] = (
            df_engineered['length_of_stay'] * df_engineered['admission_type']
        )
        print("✓ Created LOS × emergency admission interaction")

        # ========== CATEGORICAL FEATURE CREATION ==========

        # Age groups (for interpretability and non-linear age effects)
        df_engineered['age_group'] = pd.cut(
            df_engineered['age'],
            bins=[0, 40, 65, 80, 100],
            labels=['<40', '41-65', '66-80', '>80']
        )
        print("✓ Created age groups")

        # LOS categories
        df_engineered['los_category'] = pd.cut(
            df_engineered['length_of_stay'],
            bins=[0, 2, 7, 14, 100],
            labels=['Short', 'Normal', 'Extended', 'Very_Long']
        )
        print("✓ Created LOS categories")

        # Polypharmacy indicator (>5 medications = high risk)
        df_engineered['polypharmacy'] = (df_engineered['num_medications'] > 5).astype(int)
        print("✓ Created polypharmacy indicator")

        # ========== RISK SCORES ==========

        # Simple risk score based on clinical knowledge
        # LACE Index approximation (Length of stay, Acuity, Comorbidity, Emergency visits)
        df_engineered['lace_score'] = (
            np.clip(df_engineered['length_of_stay'], 0, 7) +  # Max 7 points
            df_engineered['admission_type'] * 3 +  # Emergency: 3 points
            np.clip(df_engineered['charlson_index'], 0, 5) +  # Max 5 points
            np.clip(df_engineered['prior_admissions_1year'], 0, 4)  # Max 4 points
        )
        print("✓ Created LACE-like risk score")

        # Social risk score (lack of support increases readmission)
        df_engineered['social_risk_score'] = (
            df_engineered['lives_alone'] +
            (1 - df_engineered['has_transportation']) +
            (1 - df_engineered['followup_scheduled'])
        )
        print("✓ Created social risk score")

        # ========== TEMPORAL FEATURES ==========

        # Extract month from discharge date (for seasonality)
        if 'discharge_date' in df_engineered.columns:
            df_engineered['discharge_date'] = pd.to_datetime(df_engineered['discharge_date'])
            df_engineered['discharge_month'] = df_engineered['discharge_date'].dt.month
            print("✓ Extracted discharge month")

        # Weekend discharge indicator (already have day_of_week, create binary)
        df_engineered['weekend_discharge'] = df_engineered['discharge_day_of_week'].isin(
            ['Saturday', 'Sunday']
        ).astype(int)
        print("✓ Created weekend discharge indicator")

        print(f"\n✓ Total features after engineering: {len(df_engineered.columns)}")

        return df_engineered

    def encode_categorical_features(self, df):
        """
        Encode categorical variables using one-hot encoding.

        Args:
            df (pd.DataFrame): Input dataframe

        Returns:
            pd.DataFrame: Dataframe with encoded categorical features
        """

        print("\n" + "=" * 70)
        print("STEP 3: ENCODING CATEGORICAL FEATURES")
        print("=" * 70)

        df_encoded = df.copy()

        # Identify categorical columns to encode
        categorical_cols = [
            'insurance_type',
            'admission_source',
            'discharge_destination',
            'discharge_day_of_week',
            'age_group',
            'los_category'
        ]

        # Only encode columns that exist
        categorical_cols = [col for col in categorical_cols if col in df_encoded.columns]

        # One-hot encoding
        df_encoded = pd.get_dummies(
            df_encoded,
            columns=categorical_cols,
            drop_first=True,  # Drop first category to avoid multicollinearity
            prefix=categorical_cols
        )

        print(f"✓ One-hot encoded {len(categorical_cols)} categorical features")
        print(f"✓ Total features after encoding: {len(df_encoded.columns)}")

        return df_encoded

    def remove_non_predictive_features(self, df):
        """
        Remove features that should not be used for prediction.

        This includes:
        - Identifiers (patient_id)
        - Temporal information (discharge_date)
        - Protected attributes (race - not used for prediction, only fairness monitoring)
        - Target variable (readmitted_30day)

        Args:
            df (pd.DataFrame): Input dataframe

        Returns:
            pd.DataFrame: Feature matrix (X) and target vector (y)
        """

        print("\n" + "=" * 70)
        print("STEP 4: FEATURE SELECTION")
        print("=" * 70)

        # Columns to remove
        remove_cols = ['patient_id', 'discharge_date', 'race']

        # Keep race separately for fairness auditing
        if 'race' in df.columns:
            race_data = df['race'].copy()
        else:
            race_data = None

        # Extract target variable
        if 'readmitted_30day' in df.columns:
            y = df['readmitted_30day'].copy()
        else:
            y = None

        # Remove non-predictive columns
        X = df.drop(columns=[col for col in remove_cols if col in df.columns], errors='ignore')

        if y is not None:
            X = X.drop(columns=['readmitted_30day'], errors='ignore')

        print(f"✓ Removed non-predictive features")
        print(f"✓ Final feature count: {len(X.columns)}")
        print(f"✓ Target variable shape: {y.shape if y is not None else 'N/A'}")

        # Store feature names
        if not self.is_fitted:
            self.feature_names = X.columns.tolist()

        return X, y, race_data

    def scale_features(self, X):
        """
        Standardize numeric features to zero mean and unit variance.

        Args:
            X (pd.DataFrame): Feature matrix

        Returns:
            pd.DataFrame: Scaled feature matrix
        """

        print("\n" + "=" * 70)
        print("STEP 5: FEATURE SCALING")
        print("=" * 70)

        # Identify numeric columns (exclude binary features which don't need scaling)
        binary_cols = [col for col in X.columns if X[col].nunique() == 2]
        numeric_cols = [col for col in X.columns if col not in binary_cols]

        if len(numeric_cols) == 0:
            print("✓ No numeric features to scale (all binary)")
            return X

        X_scaled = X.copy()

        if not self.is_fitted:
            # Fit scaler on training data
            self.scaler = StandardScaler()
            X_scaled[numeric_cols] = self.scaler.fit_transform(X[numeric_cols])
        else:
            # Transform using fitted scaler
            if self.scaler is not None:
                X_scaled[numeric_cols] = self.scaler.transform(X[numeric_cols])

        print(f"✓ Scaled {len(numeric_cols)} numeric features (StandardScaler)")
        print(f"✓ {len(binary_cols)} binary features unchanged")

        return X_scaled

    def preprocess(self, df, fit=False):
        """
        Complete preprocessing pipeline.

        Args:
            df (pd.DataFrame): Raw patient data
            fit (bool): If True, fit preprocessing components on this data (training set)
                       If False, transform using already-fitted components (val/test sets)

        Returns:
            tuple: (X, y, race_data) - Feature matrix, target vector, race data for fairness
        """

        if fit:
            self.is_fitted = False
            print("\n🔧 FITTING PREPROCESSING PIPELINE ON TRAINING DATA")
        else:
            print("\n🔄 TRANSFORMING DATA USING FITTED PIPELINE")

        # Step 1: Handle missing data
        df_imputed = self.handle_missing_data(df)

        # Step 2: Feature engineering
        df_engineered = self.feature_engineering(df_imputed)

        # Step 3: Encode categorical features
        df_encoded = self.encode_categorical_features(df_engineered)

        # Step 4: Remove non-predictive features
        X, y, race_data = self.remove_non_predictive_features(df_encoded)

        # Step 5: Scale features
        X_scaled = self.scale_features(X)

        if fit:
            self.is_fitted = True

        print("\n✅ PREPROCESSING COMPLETE")
        print(f"  • Feature matrix shape: {X_scaled.shape}")
        if y is not None:
            print(f"  • Target vector shape: {y.shape}")
            print(f"  • Readmission rate: {y.mean():.2%}")

        return X_scaled, y, race_data


def split_data(df, test_size=0.15, val_size=0.15, random_state=42):
    """
    Split data into training, validation, and test sets with stratification.

    Args:
        df (pd.DataFrame): Complete dataset
        test_size (float): Proportion of data for test set
        val_size (float): Proportion of data for validation set
        random_state (int): Random seed for reproducibility

    Returns:
        tuple: (df_train, df_val, df_test)
    """

    print("\n" + "=" * 70)
    print("DATA SPLITTING")
    print("=" * 70)

    # First split: Separate test set
    df_train_val, df_test = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df['readmitted_30day']  # Maintain class distribution
    )

    # Second split: Separate validation set from training
    val_size_adjusted = val_size / (1 - test_size)  # Adjust proportion
    df_train, df_val = train_test_split(
        df_train_val,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=df_train_val['readmitted_30day']
    )

    print(f"\n✓ Training set:   {len(df_train):5d} samples ({len(df_train)/len(df):.1%})")
    print(f"✓ Validation set: {len(df_val):5d} samples ({len(df_val)/len(df):.1%})")
    print(f"✓ Test set:       {len(df_test):5d} samples ({len(df_test)/len(df):.1%})")

    # Check class distribution
    print("\nClass Distribution:")
    print(f"  • Training:   {df_train['readmitted_30day'].mean():.2%} readmitted")
    print(f"  • Validation: {df_val['readmitted_30day'].mean():.2%} readmitted")
    print(f"  • Test:       {df_test['readmitted_30day'].mean():.2%} readmitted")

    return df_train, df_val, df_test


if __name__ == "__main__":
    """
    Main execution: Load data, preprocess, and save processed datasets.
    """

    print("=" * 70)
    print("HOSPITAL READMISSION PREDICTION - DATA PREPROCESSING")
    print("=" * 70)

    # Load data
    print("\nLoading data...")
    df = pd.read_csv('../data/patient_data_with_missing.csv')
    print(f"✓ Loaded {len(df)} patient records")

    # Split data FIRST (before preprocessing to prevent data leakage)
    df_train, df_val, df_test = split_data(df)

    # Initialize preprocessor
    preprocessor = DataPreprocessor()

    # Preprocess training data (FIT preprocessing pipeline)
    X_train, y_train, race_train = preprocessor.preprocess(df_train, fit=True)

    # Preprocess validation data (TRANSFORM using fitted pipeline)
    X_val, y_val, race_val = preprocessor.preprocess(df_val, fit=False)

    # Preprocess test data (TRANSFORM using fitted pipeline)
    X_test, y_test, race_test = preprocessor.preprocess(df_test, fit=False)

    # Save preprocessed data
    print("\n" + "=" * 70)
    print("SAVING PREPROCESSED DATA")
    print("=" * 70)

    # Training set
    X_train.to_csv('../data/X_train.csv', index=False)
    y_train.to_csv('../data/y_train.csv', index=False, header=['readmitted_30day'])
    print("✓ Saved training set")

    # Validation set
    X_val.to_csv('../data/X_val.csv', index=False)
    y_val.to_csv('../data/y_val.csv', index=False, header=['readmitted_30day'])
    print("✓ Saved validation set")

    # Test set
    X_test.to_csv('../data/X_test.csv', index=False)
    y_test.to_csv('../data/y_test.csv', index=False, header=['readmitted_30day'])
    race_test.to_csv('../data/race_test.csv', index=False, header=['race'])
    print("✓ Saved test set (with race data for fairness auditing)")

    print("\n✅ PREPROCESSING PIPELINE COMPLETE!")
    print(f"\n📊 Feature Summary:")
    print(f"  • Total features: {len(X_train.columns)}")
    print(f"  • Training samples: {len(X_train)}")
    print(f"  • Validation samples: {len(X_val)}")
    print(f"  • Test samples: {len(X_test)}")
