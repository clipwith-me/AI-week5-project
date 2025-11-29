"""
Hospital Readmission Prediction - Complete Pipeline

This script runs the entire AI development workflow:
1. Data Generation
2. Data Preprocessing
3. Model Training and Evaluation
4. Workflow Diagram Creation

Author: AI Development Workflow Assignment
Date: November 2025
"""

import sys
import os
from datetime import datetime


def print_section(title):
    """Print formatted section header."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def run_pipeline():
    """Execute the complete AI development pipeline."""

    start_time = datetime.now()

    print("\n" + "=" * 80)
    print("  HOSPITAL READMISSION PREDICTION - COMPLETE AI WORKFLOW")
    print("=" * 80)
    print(f"\nStarted at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    try:
        # ========== STEP 1: DATA GENERATION ==========
        print_section("STEP 1: DATA GENERATION")
        print("Generating synthetic patient data for demonstration purposes...")
        print("In production, this would connect to actual EHR systems.\n")

        import data_generator
        print("\n✅ Data generation complete!")

        # ========== STEP 2: DATA PREPROCESSING ==========
        print_section("STEP 2: DATA PREPROCESSING")
        print("Cleaning data, engineering features, and preparing train/val/test sets...\n")

        import data_preprocessing
        print("\n✅ Data preprocessing complete!")

        # ========== STEP 3: MODEL TRAINING ==========
        print_section("STEP 3: MODEL TRAINING & EVALUATION")
        print("Training Random Forest model with hyperparameter tuning...")
        print("This may take several minutes depending on your hardware.\n")

        import model_training
        print("\n✅ Model training and evaluation complete!")

        # ========== STEP 4: WORKFLOW DIAGRAM ==========
        print_section("STEP 4: WORKFLOW VISUALIZATION")
        print("Creating AI development workflow diagrams...\n")

        import create_workflow_diagram
        print("\n✅ Workflow diagrams created!")

        # ========== COMPLETION ==========
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        print("\n" + "=" * 80)
        print("  ✅ COMPLETE PIPELINE EXECUTION SUCCESSFUL!")
        print("=" * 80)
        print(f"\nCompleted at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total runtime: {duration:.1f} seconds ({duration/60:.1f} minutes)")

        print("\n" + "=" * 80)
        print("  GENERATED FILES")
        print("=" * 80)
        print("\n📁 Data Files:")
        print("  • data/patient_data_complete.csv         - Complete synthetic dataset")
        print("  • data/patient_data_with_missing.csv     - Dataset with missing values")
        print("  • data/X_train.csv, y_train.csv          - Training set")
        print("  • data/X_val.csv, y_val.csv              - Validation set")
        print("  • data/X_test.csv, y_test.csv            - Test set")
        print("  • data/race_test.csv                     - Race data for fairness audit")
        print("  • data/feature_importance.csv            - Feature importance rankings")

        print("\n📊 Model Files:")
        print("  • models/readmission_model.pkl           - Trained Random Forest model")

        print("\n📈 Visualizations:")
        print("  • diagrams/confusion_matrix.png          - Model confusion matrix")
        print("  • diagrams/roc_curve.png                 - ROC curve")
        print("  • diagrams/feature_importance.png        - Top feature importances")
        print("  • diagrams/workflow_diagram.png          - Detailed workflow diagram")
        print("  • diagrams/workflow_simple.png           - Simple workflow diagram")

        print("\n📄 Documentation:")
        print("  • ASSIGNMENT_ANSWERS.md                  - Complete assignment answers")
        print("  • README.md                              - Project documentation")

        print("\n" + "=" * 80)
        print("  NEXT STEPS")
        print("=" * 80)
        print("\n1. Review ASSIGNMENT_ANSWERS.md for complete written answers")
        print("2. Examine generated visualizations in diagrams/")
        print("3. Review model performance metrics in the output above")
        print("4. Convert ASSIGNMENT_ANSWERS.md to PDF for submission")
        print("5. Share PDF as article in PLP Academy Community")
        print("6. Push code to GitHub repository")

        print("\n" + "=" * 80 + "\n")

    except Exception as e:
        print("\n" + "=" * 80)
        print("  ❌ PIPELINE EXECUTION FAILED")
        print("=" * 80)
        print(f"\nError: {str(e)}")
        print("\nPlease check the error message and try again.")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    # Create necessary directories
    os.makedirs('../data', exist_ok=True)
    os.makedirs('../models', exist_ok=True)
    os.makedirs('../diagrams', exist_ok=True)

    # Run pipeline
    run_pipeline()
