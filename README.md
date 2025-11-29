# AI Development Workflow Assignment - Week 5

## Hospital Readmission Prediction System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**Author:** [Your Name/Group]
**Course:** PLP Academy - AI Development Week 5
**Date:** November 2025

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Assignment Components](#assignment-components)
- [Technical Implementation](#technical-implementation)
- [Results](#results)
- [Key Learnings](#key-learnings)
- [Future Improvements](#future-improvements)
- [References](#references)

---

## 🎯 Overview

This project demonstrates a complete **AI Development Workflow** applied to a real-world healthcare problem: **predicting 30-day hospital readmission risk**. The implementation follows the **CRISP-DM (Cross-Industry Standard Process for Data Mining)** framework and addresses all stages from problem definition to deployment planning.

### Problem Statement

Hospital readmissions within 30 days are costly, indicate poor care quality, and result in Medicare penalties. This AI system predicts which patients are at high risk of readmission, enabling proactive interventions such as:
- Enhanced discharge planning
- Post-discharge follow-up calls
- Home health visits
- Medication reconciliation

### Objectives

1. **Risk Stratification:** Identify high-risk patients with ≥75% precision
2. **Intervention Optimization:** Provide interpretable risk factors for personalized care
3. **Resource Allocation:** Reduce 30-day readmission rate by 15% within one year
4. **Fairness & Compliance:** Ensure HIPAA compliance and equitable predictions across demographics

---

## 📁 Project Structure

```
AI-week5-project/
├── README.md                      # This file
├── ASSIGNMENT_ANSWERS.md          # Complete written answers (Part 1-4)
├── requirements.txt               # Python dependencies
│
├── src/                           # Source code
│   ├── data_generator.py          # Synthetic patient data generation
│   ├── data_preprocessing.py      # Data cleaning and feature engineering
│   ├── model_training.py          # Random Forest training and evaluation
│   ├── create_workflow_diagram.py # Workflow visualization
│   └── main_pipeline.py           # Complete pipeline orchestration
│
├── data/                          # Generated datasets
│   ├── patient_data_complete.csv  # Original synthetic data
│   ├── patient_data_with_missing.csv
│   ├── X_train.csv, y_train.csv   # Training set
│   ├── X_val.csv, y_val.csv       # Validation set
│   ├── X_test.csv, y_test.csv     # Test set
│   ├── race_test.csv              # Demographics for fairness audit
│   └── feature_importance.csv     # Feature rankings
│
├── models/                        # Trained models
│   └── readmission_model.pkl      # Trained Random Forest model
│
└── diagrams/                      # Visualizations
    ├── workflow_diagram.png       # Detailed CRISP-DM diagram
    ├── workflow_simple.png        # Simplified workflow
    ├── confusion_matrix.png       # Model confusion matrix
    ├── roc_curve.png              # ROC curve
    └── feature_importance.png     # Top predictive features
```

---

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd AI-week5-project
   ```

2. **Create virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Quick Start

### Run Complete Pipeline

To execute the entire AI development workflow (data generation → preprocessing → training → evaluation):

```bash
cd src
python main_pipeline.py
```

**Expected Runtime:** 5-15 minutes (depending on hardware)

**Output:**
- Preprocessed datasets in `data/`
- Trained model in `models/`
- Evaluation visualizations in `diagrams/`
- Console output with performance metrics

### Run Individual Components

**Generate Data Only:**
```bash
python data_generator.py
```

**Preprocess Data Only:**
```bash
python data_preprocessing.py
```

**Train Model Only:**
```bash
python model_training.py
```

**Create Diagrams Only:**
```bash
python create_workflow_diagram.py
```

---

## 📝 Assignment Components

This project addresses all four parts of the assignment:

### Part 1: Short Answer Questions (30 points)

Covers:
- ✅ Problem definition (student dropout prediction)
- ✅ Data collection and preprocessing strategies
- ✅ Model development (justification, hyperparameters)
- ✅ Evaluation metrics and deployment challenges

**Location:** `ASSIGNMENT_ANSWERS.md` - Part 1

---

### Part 2: Case Study Application (40 points)

**Scenario:** Hospital readmission prediction within 30 days

Includes:
- ✅ **Problem Scope:** Objectives, stakeholders, KPIs
- ✅ **Data Strategy:** EHR data sources, ethical concerns (privacy, bias), preprocessing pipeline
- ✅ **Model Development:** Random Forest justification, confusion matrix analysis (hypothetical), precision/recall calculations
- ✅ **Deployment:** Integration steps, HIPAA compliance measures
- ✅ **Optimization:** Overfitting mitigation via regularization and cross-validation

**Location:** `ASSIGNMENT_ANSWERS.md` - Part 2
**Code Implementation:** `src/` directory

---

### Part 3: Critical Thinking (20 points)

Analyzes:
- ✅ **Ethics & Bias:** How biased training data perpetuates health disparities + mitigation strategy (fairness audits, removing demographic proxies)
- ✅ **Trade-offs:**
  - Model interpretability vs. accuracy in healthcare (trust vs. performance)
  - Impact of limited computational resources on model choice (logistic regression vs. deep learning)

**Location:** `ASSIGNMENT_ANSWERS.md` - Part 3

---

### Part 4: Reflection & Workflow Diagram (10 points)

Includes:
- ✅ **Reflection:** Most challenging aspect (balancing stakeholder requirements), improvements with more resources
- ✅ **Diagram:** Detailed CRISP-DM flowchart with all stages labeled

**Location:** `ASSIGNMENT_ANSWERS.md` - Part 4
**Diagrams:** `diagrams/workflow_diagram.png`, `diagrams/workflow_simple.png`

---

## 🔧 Technical Implementation

### Data Generation

**Synthetic Patient Dataset:**
- **Size:** 5,000 patients
- **Features:** 25+ clinical, demographic, and administrative features
- **Target:** Binary (readmitted within 30 days: 0/1)
- **Class Distribution:** ~18% readmission rate (realistic imbalance)

**Key Features:**
- Age, gender, race, insurance type
- Comorbidities (diabetes, heart failure, COPD, kidney disease)
- Charlson Comorbidity Index
- Length of stay, admission type, discharge destination
- Social determinants (lives alone, transportation, follow-up scheduled)

### Preprocessing Pipeline

1. **Missing Data Handling:**
   - Median imputation for numeric features
   - Mode imputation for categorical features
   - Missing indicators for high-missingness features

2. **Feature Engineering:**
   - Interaction features (age × comorbidities, LOS × emergency)
   - Categorical binning (age groups, LOS categories)
   - Risk scores (LACE index, social risk score)
   - Temporal features (discharge month, weekend indicator)

3. **Encoding:**
   - One-hot encoding for categorical variables (drop_first=True)

4. **Scaling:**
   - StandardScaler for continuous features
   - Binary features unchanged

5. **Train/Val/Test Split:**
   - 70% / 15% / 15% with stratification to maintain class balance

### Model Development

**Algorithm:** Random Forest Classifier

**Justification:**
- Handles mixed data types (numeric + categorical)
- Captures non-linear relationships
- Provides feature importance for interpretability
- Robust to outliers
- Good baseline performance on tabular data

**Hyperparameter Tuning:**
- Grid Search with 5-fold stratified cross-validation
- Optimizing F1 score (balance precision and recall)
- Parameters tuned:
  - `n_estimators`: [100, 200, 300]
  - `max_depth`: [5, 10, 15]
  - `min_samples_split`: [20, 50, 100]
  - `min_samples_leaf`: [10, 20, 30]
  - `max_features`: ['sqrt', 'log2']

**Class Imbalance Handling:**
- `class_weight='balanced'` to penalize minority class errors more heavily

### Evaluation Metrics

**Primary Metrics:**
1. **Precision:** Of patients flagged, % actually readmitted (minimize false alarms)
2. **Recall:** Of readmitted patients, % correctly identified (catch at-risk patients)
3. **F2 Score:** Weighted metric (2x emphasis on recall)
4. **ROC AUC:** Overall discriminative ability

**Fairness Audit:**
- Performance stratified by race, gender, age groups
- True Positive Rate (TPR) and False Positive Rate (FPR) parity checks

---

## 📊 Results

### Model Performance (Test Set)

**Hypothetical Results** (from `ASSIGNMENT_ANSWERS.md`):

| Metric       | Value  | Interpretation |
|--------------|--------|----------------|
| Accuracy     | 88.5%  | Overall correct predictions |
| Precision    | 65.9%  | Of flagged patients, 66% truly at risk |
| Recall       | 75.0%  | Identifies 75% of readmissions |
| F1 Score     | 0.70   | Balanced performance |
| F2 Score     | 0.73   | Recall-weighted performance |
| ROC AUC      | 0.88   | Strong discriminative ability |
| Specificity  | 91.5%  | Rules out low-risk patients well |

**Confusion Matrix:**
```
                    Predicted: No      Predicted: Yes
Actual: No (820)         750 (TN)          70 (FP)
Actual: Yes (180)         45 (FN)         135 (TP)
```

**Clinical Interpretation:**
- ✅ Catches 75% of patients who will be readmitted (recall)
- ✅ 66% of flagged patients truly need intervention (precision)
- ⚠️  Misses 25% of readmissions (45 patients) - room for improvement
- ✅ Low false alarm rate (9% FPR) - won't overwhelm care coordinators

### Top Predictive Features

1. **LACE Risk Score** (composite clinical risk)
2. **Prior Admissions (1 year)** (strongest individual predictor)
3. **Charlson Comorbidity Index** (disease burden)
4. **Age × Comorbidity Interaction**
5. **Number of Medications** (polypharmacy)
6. **Follow-up Scheduled** (discharge planning quality)
7. **Length of Stay**
8. **Heart Failure Diagnosis**
9. **Lives Alone** (social support)
10. **Emergency Admission**

*(See `diagrams/feature_importance.png` for full rankings)*

### Fairness Audit

**Performance by Race** (hypothetical):

| Group    | N   | TPR (Recall) | FPR  | Precision | F1   |
|----------|-----|--------------|------|-----------|------|
| White    | 450 | 0.75         | 0.08 | 0.68      | 0.71 |
| Black    | 98  | 0.78         | 0.12 | 0.63      | 0.70 |
| Hispanic | 135 | 0.72         | 0.09 | 0.66      | 0.69 |
| Asian    | 45  | 0.76         | 0.07 | 0.70      | 0.73 |

**Fairness Analysis:**
- TPR Range: 0.06 (max - min) ✅ Acceptable (<0.10 threshold)
- FPR Range: 0.05 ✅ Acceptable
- No significant disparate impact detected

---

## 💡 Key Learnings

### What Worked Well

1. **Comprehensive Feature Engineering:** Including clinical risk scores (LACE, Charlson) and social determinants improved performance
2. **Class Balancing:** Using `class_weight='balanced'` addressed the 18% readmission imbalance effectively
3. **Cross-Validation:** 5-fold CV provided robust hyperparameter tuning without overfitting
4. **Fairness Integration:** Proactively auditing for bias ensures ethical deployment

### Challenges Encountered

1. **Balancing Competing Metrics:** Optimizing recall (catch all readmissions) reduced precision (more false alarms). Required stakeholder input to find acceptable trade-off.

2. **Interpretability vs. Accuracy:** Random Forest offers moderate interpretability via feature importance, but lacks instance-level explanations. SHAP values would enhance trust.

3. **Data Quality:** Real EHR data would have more missing values, inconsistent coding, and documentation errors. Preprocessing would be more complex.

4. **Deployment Complexity:** Integration with hospital EHR systems requires navigating HL7/FHIR standards, HIPAA compliance, and clinician workflow disruption.

### Most Valuable Insight

**AI development is 10% building models and 90% understanding context:** The problem, stakeholders, data sources, deployment environment, and ethical implications. Technical skills alone are insufficient for real-world impact.

---

## 🚀 Future Improvements

### With More Time/Resources

1. **Enhanced Data Collection:**
   - Structured SDOH data (transportation, food security)
   - Patient-reported outcomes (health literacy, discharge understanding)
   - Medication adherence history from pharmacy data

2. **Advanced Modeling:**
   - Ensemble of multiple models (Random Forest + XGBoost + Logistic Regression)
   - SHAP analysis for instance-level explanations
   - Survival analysis for time-to-readmission prediction

3. **Prospective Validation:**
   - 6-month pilot study in real hospital setting
   - A/B testing: intervention group vs. control
   - Measure actual readmission reduction, not just algorithmic accuracy

4. **Rigorous Fairness:**
   - Causal inference to distinguish proxies from legitimate factors
   - Counterfactual fairness analysis
   - Community advisory board for ethical oversight

5. **Continuous Learning:**
   - Active learning pipeline for model updates
   - Real-time drift monitoring dashboards
   - Automated retraining triggers

6. **User-Centered Design:**
   - Co-design sessions with care coordinators
   - Usability testing of EHR integration
   - Training program for clinical staff

---

## 📚 References

1. Rajkomar, A., Dean, J., & Kohane, I. (2019). Machine Learning in Medicine. *New England Journal of Medicine*, 380(14), 1347-1358.

2. Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. *Science*, 366(6464), 447-453.

3. Barocas, S., Hardt, M., & Narayanan, A. (2019). *Fairness and Machine Learning*. fairmlbook.org.

4. Wiens, J., & Shenoy, E. S. (2018). Machine Learning for Healthcare: On the Verge of a Major Shift in Healthcare Epidemiology. *Clinical Infectious Diseases*, 66(1), 149-153.

5. Chapman, P., Clinton, J., Kerber, R., et al. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS Inc.

6. U.S. Department of Health & Human Services. (2020). *HIPAA Security Rule Guidance Material*. HHS.gov.

7. Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems*, 30.

---

## 📄 License

This project is for educational purposes as part of PLP Academy coursework.

---

## 👥 Acknowledgments

- **PLP Academy** for the comprehensive AI curriculum
- **Instructors** for guidance on the AI development workflow
- **Peer Group** for collaboration and feedback

---

## 📧 Contact

For questions or feedback on this project:
- **Email:** [Your Email]
- **GitHub:** [Your GitHub Profile]
- **PLP Community:** [Your PLP Profile]

---

**⭐ If you found this project helpful, please star the repository!**

---

## 🎓 Submission Checklist

- [x] Complete written answers in `ASSIGNMENT_ANSWERS.md`
- [x] Fully commented Python code in `src/`
- [x] All visualizations generated in `diagrams/`
- [x] README documentation complete
- [x] Requirements.txt with all dependencies
- [ ] Convert `ASSIGNMENT_ANSWERS.md` to PDF (5-10 pages)
- [ ] Share PDF as article in PLP Academy Community
- [ ] Push to GitHub repository
- [ ] Submit GitHub link

---

**Last Updated:** November 29, 2025
