"""
Hospital Readmission Prediction - Model Training and Evaluation

This module implements:
- Random Forest model training
- Hyperparameter tuning using Grid Search
- Model evaluation with multiple metrics
- Confusion matrix analysis
- Feature importance analysis

Author: AI Development Workflow Assignment
Date: November 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    precision_score, recall_score, f1_score, accuracy_score, precision_recall_curve
)
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)


class ReadmissionPredictor:
    """
    Random Forest-based hospital readmission prediction model.

    This class handles model training, hyperparameter tuning, and evaluation.
    """

    def __init__(self, random_state=42):
        """
        Initialize the predictor.

        Args:
            random_state (int): Random seed for reproducibility
        """
        self.model = None
        self.best_params = None
        self.feature_names = None
        self.random_state = random_state

    def train_baseline_model(self, X_train, y_train):
        """
        Train a baseline Random Forest model with default parameters.

        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training labels

        Returns:
            RandomForestClassifier: Trained model
        """

        print("\n" + "=" * 70)
        print("TRAINING BASELINE MODEL")
        print("=" * 70)

        # Default Random Forest with reasonable parameters
        baseline_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            max_features='sqrt',
            class_weight='balanced',  # Handle class imbalance
            random_state=self.random_state,
            n_jobs=-1
        )

        # Train model
        baseline_model.fit(X_train, y_train)

        print(f"✓ Trained baseline Random Forest")
        print(f"  • n_estimators: 100")
        print(f"  • max_depth: 10")
        print(f"  • class_weight: balanced (to handle imbalance)")

        return baseline_model

    def hyperparameter_tuning(self, X_train, y_train, cv=5):
        """
        Perform hyperparameter tuning using Grid Search with cross-validation.

        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training labels
            cv (int): Number of cross-validation folds

        Returns:
            RandomForestClassifier: Best model from grid search
        """

        print("\n" + "=" * 70)
        print("HYPERPARAMETER TUNING (GRID SEARCH)")
        print("=" * 70)

        # Define parameter grid to combat overfitting
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 10, 15],
            'min_samples_split': [20, 50, 100],
            'min_samples_leaf': [10, 20, 30],
            'max_features': ['sqrt', 'log2']
        }

        print(f"\nParameter Grid:")
        for param, values in param_grid.items():
            print(f"  • {param}: {values}")

        # Stratified K-Fold cross-validation
        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)

        # Grid Search
        grid_search = GridSearchCV(
            estimator=RandomForestClassifier(
                class_weight='balanced',
                random_state=self.random_state,
                n_jobs=-1
            ),
            param_grid=param_grid,
            cv=cv_splitter,
            scoring='f1',  # Optimize F1 score (balance precision and recall)
            n_jobs=-1,
            verbose=1
        )

        print(f"\n🔍 Running Grid Search with {cv}-fold cross-validation...")
        print(f"   Optimizing for: F1 Score")
        print(f"   Total combinations: {np.prod([len(v) for v in param_grid.values()])}")

        # Fit grid search
        grid_search.fit(X_train, y_train)

        # Best parameters
        self.best_params = grid_search.best_params_
        best_score = grid_search.best_score_

        print(f"\n✓ Grid Search Complete!")
        print(f"\nBest Parameters:")
        for param, value in self.best_params.items():
            print(f"  • {param}: {value}")
        print(f"\nBest Cross-Validation F1 Score: {best_score:.4f}")

        return grid_search.best_estimator_

    def train(self, X_train, y_train, tune_hyperparameters=True):
        """
        Train the readmission prediction model.

        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training labels
            tune_hyperparameters (bool): Whether to perform hyperparameter tuning

        Returns:
            self
        """

        self.feature_names = X_train.columns.tolist()

        if tune_hyperparameters:
            # Hyperparameter tuning
            self.model = self.hyperparameter_tuning(X_train, y_train)
        else:
            # Baseline model
            self.model = self.train_baseline_model(X_train, y_train)

        print(f"\n✅ Model Training Complete!")

        return self

    def predict(self, X):
        """
        Make binary predictions.

        Args:
            X (pd.DataFrame): Features

        Returns:
            np.array: Binary predictions (0 or 1)
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call train() first.")

        return self.model.predict(X)

    def predict_proba(self, X):
        """
        Predict readmission probabilities.

        Args:
            X (pd.DataFrame): Features

        Returns:
            np.array: Probabilities of readmission (class 1)
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call train() first.")

        return self.model.predict_proba(X)[:, 1]

    def evaluate(self, X, y, dataset_name='Test'):
        """
        Comprehensive model evaluation.

        Args:
            X (pd.DataFrame): Features
            y (pd.Series): True labels
            dataset_name (str): Name of dataset (for reporting)

        Returns:
            dict: Evaluation metrics
        """

        print("\n" + "=" * 70)
        print(f"MODEL EVALUATION - {dataset_name.upper()} SET")
        print("=" * 70)

        # Predictions
        y_pred = self.predict(X)
        y_pred_proba = self.predict_proba(X)

        # Calculate metrics
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred)
        recall = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        f2 = (5 * precision * recall) / (4 * precision + recall) if (precision + recall) > 0 else 0
        roc_auc = roc_auc_score(y, y_pred_proba)

        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        tn, fp, fn, tp = cm.ravel()

        # Additional metrics
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value

        # Print results
        print(f"\n📊 Performance Metrics:")
        print(f"  • Accuracy:    {accuracy:.4f} ({accuracy:.2%})")
        print(f"  • Precision:   {precision:.4f} ({precision:.2%})")
        print(f"  • Recall:      {recall:.4f} ({recall:.2%})")
        print(f"  • F1 Score:    {f1:.4f}")
        print(f"  • F2 Score:    {f2:.4f} (weights recall 2x)")
        print(f"  • ROC AUC:     {roc_auc:.4f}")
        print(f"  • Specificity: {specificity:.4f} ({specificity:.2%})")

        print(f"\n📋 Confusion Matrix:")
        print(f"  • True Negatives (TN):  {tn:5d}")
        print(f"  • False Positives (FP): {fp:5d}")
        print(f"  • False Negatives (FN): {fn:5d}")
        print(f"  • True Positives (TP):  {tp:5d}")

        print(f"\n💡 Clinical Interpretation:")
        print(f"  • Of {tp + fn} patients who were readmitted:")
        print(f"    - {tp} ({recall:.1%}) were correctly identified (Recall)")
        print(f"    - {fn} ({(1-recall):.1%}) were missed (False Negatives)")
        print(f"\n  • Of {tp + fp} patients flagged as high-risk:")
        print(f"    - {tp} ({precision:.1%}) were actually readmitted (Precision)")
        print(f"    - {fp} ({(1-precision):.1%}) were false alarms (False Positives)")

        # Store metrics
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'f2': f2,
            'roc_auc': roc_auc,
            'specificity': specificity,
            'confusion_matrix': cm,
            'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp
        }

        return metrics

    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """
        Plot confusion matrix heatmap.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save figure (optional)
        """

        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['No Readmission', 'Readmission'],
            yticklabels=['No Readmission', 'Readmission'],
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix - Hospital Readmission Prediction', fontsize=14, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved confusion matrix: {save_path}")

        plt.show()

    def plot_roc_curve(self, X, y, save_path=None):
        """
        Plot ROC curve.

        Args:
            X: Features
            y: True labels
            save_path: Path to save figure (optional)
        """

        y_pred_proba = self.predict_proba(X)
        fpr, tpr, thresholds = roc_curve(y, y_pred_proba)
        roc_auc = roc_auc_score(y, y_pred_proba)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate (Recall)', fontsize=12)
        plt.title('ROC Curve - Readmission Prediction', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved ROC curve: {save_path}")

        plt.show()

    def plot_feature_importance(self, top_n=20, save_path=None):
        """
        Plot top feature importances.

        Args:
            top_n: Number of top features to display
            save_path: Path to save figure (optional)
        """

        if self.model is None:
            raise ValueError("Model has not been trained yet.")

        # Get feature importances
        importances = self.model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)

        # Top N features
        top_features = feature_importance_df.head(top_n)

        # Plot
        plt.figure(figsize=(10, 8))
        sns.barplot(data=top_features, y='feature', x='importance', palette='viridis')
        plt.title(f'Top {top_n} Feature Importances - Random Forest', fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved feature importance plot: {save_path}")

        plt.show()

        # Print top features
        print("\n" + "=" * 70)
        print(f"TOP {top_n} MOST IMPORTANT FEATURES")
        print("=" * 70)
        for idx, row in top_features.iterrows():
            print(f"{row['feature']:40s} {row['importance']:.4f}")

        return feature_importance_df

    def save_model(self, filepath):
        """
        Save trained model to disk.

        Args:
            filepath (str): Path to save model
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet.")

        joblib.dump(self.model, filepath)
        print(f"✓ Saved model to: {filepath}")

    def load_model(self, filepath):
        """
        Load trained model from disk.

        Args:
            filepath (str): Path to model file
        """
        self.model = joblib.load(filepath)
        print(f"✓ Loaded model from: {filepath}")


def fairness_audit(y_true, y_pred, y_pred_proba, sensitive_attribute, attribute_name='Sensitive Attribute'):
    """
    Conduct fairness audit across demographic groups.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Prediction probabilities
        sensitive_attribute: Demographic group labels (e.g., race)
        attribute_name: Name of the attribute for reporting
    """

    print("\n" + "=" * 70)
    print(f"FAIRNESS AUDIT - {attribute_name.upper()}")
    print("=" * 70)

    groups = np.unique(sensitive_attribute)

    results = []

    for group in groups:
        mask = sensitive_attribute == group
        n_samples = mask.sum()

        if n_samples < 10:  # Skip groups with very few samples
            continue

        # Calculate metrics for this group
        cm = confusion_matrix(y_true[mask], y_pred[mask])
        if cm.size == 4:
            tn, fp, fn, tp = cm.ravel()
        else:
            continue

        # Metrics
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # Recall / True Positive Rate
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * (precision * tpr) / (precision + tpr) if (precision + tpr) > 0 else 0

        results.append({
            'Group': group,
            'N': n_samples,
            'TPR (Recall)': tpr,
            'FPR': fpr,
            'Precision': precision,
            'F1 Score': f1
        })

    # Display results
    results_df = pd.DataFrame(results)
    print("\n" + results_df.to_string(index=False))

    # Check for disparities
    print("\n⚖️  Fairness Analysis:")
    tpr_range = results_df['TPR (Recall)'].max() - results_df['TPR (Recall)'].min()
    fpr_range = results_df['FPR'].max() - results_df['FPR'].min()

    print(f"  • TPR Range: {tpr_range:.3f} (max - min across groups)")
    print(f"  • FPR Range: {fpr_range:.3f} (max - min across groups)")

    if tpr_range > 0.10:
        print(f"  ⚠️  WARNING: Large TPR disparity detected (>{0.10:.2f})")
        print(f"     Some groups may not receive equal benefit from the model")

    if fpr_range > 0.10:
        print(f"  ⚠️  WARNING: Large FPR disparity detected (>{0.10:.2f})")
        print(f"     Some groups may be unfairly flagged more often")

    return results_df


if __name__ == "__main__":
    """
    Main execution: Train and evaluate readmission prediction model.
    """

    print("=" * 70)
    print("HOSPITAL READMISSION PREDICTION - MODEL TRAINING")
    print("=" * 70)

    # Load preprocessed data
    print("\nLoading preprocessed data...")
    X_train = pd.read_csv('../data/X_train.csv')
    y_train = pd.read_csv('../data/y_train.csv')['readmitted_30day']
    X_val = pd.read_csv('../data/X_val.csv')
    y_val = pd.read_csv('../data/y_val.csv')['readmitted_30day']
    X_test = pd.read_csv('../data/X_test.csv')
    y_test = pd.read_csv('../data/y_test.csv')['readmitted_30day']
    race_test = pd.read_csv('../data/race_test.csv')['race']

    print(f"✓ Loaded data successfully")
    print(f"  • Training:   {len(X_train)} samples")
    print(f"  • Validation: {len(X_val)} samples")
    print(f"  • Test:       {len(X_test)} samples")

    # Initialize predictor
    predictor = ReadmissionPredictor(random_state=42)

    # Train model with hyperparameter tuning
    predictor.train(X_train, y_train, tune_hyperparameters=True)

    # Evaluate on validation set
    val_metrics = predictor.evaluate(X_val, y_val, dataset_name='Validation')

    # Evaluate on test set
    test_metrics = predictor.evaluate(X_test, y_test, dataset_name='Test')

    # Plot confusion matrix
    predictor.plot_confusion_matrix(
        y_test,
        predictor.predict(X_test),
        save_path='../diagrams/confusion_matrix.png'
    )

    # Plot ROC curve
    predictor.plot_roc_curve(X_test, y_test, save_path='../diagrams/roc_curve.png')

    # Feature importance
    feature_importance_df = predictor.plot_feature_importance(
        top_n=20,
        save_path='../diagrams/feature_importance.png'
    )

    # Fairness audit
    y_pred_test = predictor.predict(X_test)
    y_pred_proba_test = predictor.predict_proba(X_test)
    fairness_results = fairness_audit(
        y_test.values,
        y_pred_test,
        y_pred_proba_test,
        race_test.values,
        attribute_name='Race'
    )

    # Save model
    predictor.save_model('../models/readmission_model.pkl')

    # Save feature importance
    feature_importance_df.to_csv('../data/feature_importance.csv', index=False)

    print("\n" + "=" * 70)
    print("✅ MODEL TRAINING AND EVALUATION COMPLETE!")
    print("=" * 70)
