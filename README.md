# Bank Marketing Term Deposit Prediction - Implementation

## Project Overview
This project implements a machine learning solution to predict whether a bank client will subscribe to a term deposit based on marketing campaign data. The implementation follows the experimental plan outlined in [Project-Proposal.md](Project-Proposal.md).

## Dataset
- **Source:** UCI Machine Learning Repository - Bank Marketing Data Set
- **Size:** 45,211 instances, 17 attributes
- **Target Variable:** Binary classification (yes/no for term deposit subscription)
- **File:** `bank-full.csv` (semicolon-separated)

## Implementation Structure

### Files in This Project

#### 1. `starter.py`
**Purpose:** Data validation and preprocessing proof-of-concept

**What it does:**
- Loads the bank marketing dataset
- Validates data integrity
- Performs preprocessing steps:
  - Label encoding for target variable (yes/no → 1/0)
  - One-hot encoding for categorical features
  - Train/test split (80/20) with stratification
  - Feature scaling using StandardScaler
- Demonstrates that the data is ready for model training

**Key Features:**
- Handles imbalanced data with stratified sampling
- Prevents data leakage (scaler fitted on training set only)
- Validates all preprocessing steps

---

#### 2. `model_training.py`
**Purpose:** Implementation of Step 3 - Model Implementation & Training

**What it does:**
- Implements four classification algorithms:
  1. **Decision Tree:** Baseline interpretable model
  2. **Support Vector Machine (SVM):** Advanced hyperplane-based classifier
  3. **Random Forest:** Ensemble method using bagging
  4. **Gradient Boosting:** Advanced ensemble method using boosting
  
- Trains all models on the same training set
- Evaluates models using comprehensive metrics:
  - Accuracy
  - Precision & Recall
  - F1-Score
  - ROC-AUC Score
  - Confusion Matrix
  - Classification Report

- Compares model performance
- Generates visualization outputs:
  - ROC curves comparison
  - Confusion matrices

**Model Parameters:**

```python
# Decision Tree
- max_depth=10
- min_samples_split=20
- min_samples_leaf=10

# SVM
- kernel='rbf'
- C=1.0
- gamma='scale'
- probability=True

# Random Forest
- n_estimators=100
- max_depth=15
- min_samples_split=20
- min_samples_leaf=10

# Gradient Boosting
- n_estimators=100
- learning_rate=0.1
- max_depth=5
- min_samples_split=20
- min_samples_leaf=10
```

---

## How to Run

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Step-by-Step Execution

#### Step 1: Validate Data (Optional)
```bash
python starter.py
```
This confirms the dataset loads correctly and preprocessing works.

#### Step 2: Train and Evaluate Models
```bash
python model_training.py
```

This will:
1. Load and preprocess the data
2. Train all four models (Decision Tree, SVM, Random Forest, Gradient Boosting)
3. Evaluate each model with comprehensive metrics
4. Generate comparison summary
5. Create visualization files:
   - `roc_curves.png`
   - `confusion_matrices.png`

---

## Expected Output

### Console Output Structure

```
============================================================
BANK MARKETING TERM DEPOSIT PREDICTION
Step 3: Model Implementation & Training
============================================================

Data loaded successfully!
Dataset shape: (45211, 17)
One-Hot Encoding complete. Total features: 51

Class Distribution:
No (0): 39922 (88.30%)
Yes (1): 5289 (11.70%)

Training set size: (36168, 51)
Testing set size: (9043, 51)
Feature scaling complete.

============================================================
TRAINING MODEL 1: Decision Tree
============================================================
Decision Tree training complete!

============================================================
TRAINING MODEL 2: Support Vector Machine (SVM)
============================================================
SVM training complete!

============================================================
TRAINING MODEL 3: Random Forest (Ensemble Method)
============================================================
Random Forest training complete!

============================================================
TRAINING MODEL 4: Gradient Boosting (Ensemble Method)
============================================================
Gradient Boosting training complete!

============================================================
EVALUATING: Decision Tree
============================================================

Accuracy:  0.XXXX
Precision: 0.XXXX
Recall:    0.XXXX
F1-Score:  0.XXXX
ROC-AUC:   0.XXXX

[... similar output for SVM and Random Forest ...]

============================================================
MODEL COMPARISON SUMMARY
============================================================

           Model  Accuracy  Precision  Recall  F1-Score  ROC-AUC
   Decision Tree    0.XXXX     0.XXXX  0.XXXX    0.XXXX   0.XXXX
             SVM    0.XXXX     0.XXXX  0.XXXX    0.XXXX   0.XXXX
   Random Forest    0.XXXX     0.XXXX  0.XXXX    0.XXXX   0.XXXX
Gradient Boosting    0.XXXX     0.XXXX  0.XXXX    0.XXXX   0.XXXX

============================================================
BEST MODEL: [Model Name]
F1-Score: 0.XXXX
ROC-AUC: 0.XXXX
============================================================
```

---

## Evaluation Metrics Explained

### Why These Metrics?

Since this is a **marketing problem** with **imbalanced classes** (88% No, 12% Yes), we cannot rely on accuracy alone. Here's why each metric matters:

1. **Accuracy:** Overall correctness, but can be misleading with imbalanced data
2. **Precision:** Of all predicted "Yes", how many were correct? (Important to avoid wasting resources on false leads)
3. **Recall:** Of all actual "Yes", how many did we catch? (Important to not miss potential customers)
4. **F1-Score:** Harmonic mean of precision and recall (best overall metric for imbalanced data)
5. **ROC-AUC:** Measures model's ability to distinguish between classes across all thresholds

### Confusion Matrix Interpretation

```
              Predicted No  Predicted Yes
Actual No           TN            FP
Actual Yes          FN            TP
```

- **TN (True Negative):** Correctly predicted "No" - saved resources
- **FP (False Positive):** Predicted "Yes" but was "No" - wasted marketing effort
- **FN (False Negative):** Predicted "No" but was "Yes" - missed opportunity
- **TP (True Positive):** Correctly predicted "Yes" - successful targeting!

---

## Project Workflow (Overall)

```
Project-Proposal.md
        ↓
[Step 1: Data Preprocessing] → starter.py (COMPLETE ✓)
        ↓
[Step 2: Train/Test Split] → starter.py (COMPLETE ✓)
        ↓
[Step 3: Model Implementation & Training] → model_training.py (COMPLETE ✓)
        ↓
[Step 4: Evaluation Metrics] → model_training.py (COMPLETE ✓)
        ↓
[Next: Final Report & Analysis]
```

---

## Key Implementation Decisions

### 1. Handling Imbalanced Data
- **Strategy:** Stratified sampling in train/test split
- **Why:** Ensures both sets maintain the 88:12 ratio
- **Alternative:** Could use SMOTE or class weights (future enhancement)

### 2. Feature Scaling
- **Strategy:** StandardScaler applied after encoding
- **Why:** Critical for SVM performance (distance-based algorithm)
- **Note:** Decision Tree and Random Forest don't require scaling, but it doesn't hurt

### 3. Model Selection
- **Decision Tree:** Interpretable baseline
- **SVM:** Tests performance of margin-based classification
- **Random Forest:** Ensemble method using bagging (parallel tree building)
- **Gradient Boosting:** Advanced ensemble using boosting (sequential tree building)

### 4. Hyperparameter Choices
- **Conservative approach:** Parameters chosen to prevent overfitting
- **Decision Tree depth limited:** Prevents learning noise
- **Random Forest:** 100 trees balances accuracy and computation time

---

## Next Steps (Step 4 & Beyond)

1. **Hyperparameter Tuning:** Use GridSearchCV or RandomizedSearchCV
2. **Feature Importance Analysis:** Identify which features matter most
3. **Cost-Benefit Analysis:** Assign different costs to FP and FN
4. **Model Deployment:** Save best model using joblib/pickle
5. **Final Report:** Document findings and business recommendations

---

## File Dependencies

```
bank-full.csv (data)
    ↓
starter.py (preprocessing validation)
    ↓
model_training.py (model implementation)
    ↓
Output files:
  - roc_curves.png
  - confusion_matrices.png
  - Console metrics and comparison
```

---

## Troubleshooting

### Common Issues

**Issue:** `FileNotFoundError: bank-full.csv`
- **Solution:** Ensure the CSV file is in the same directory as the script

**Issue:** Low recall for "Yes" class
- **Solution:** This is expected with imbalanced data. Consider adjusting decision thresholds or using resampling techniques

**Issue:** SVM taking too long
- **Solution:** Reduce dataset size for testing or use `kernel='linear'` for faster training

---

## References
- UCI Machine Learning Repository: Bank Marketing Data Set
- Course: ECE 50836
- Implementation follows scikit-learn best practices

---

## Author Notes
This implementation completes **Step 3** of the experimental plan:
- ✅ Decision Tree implemented and trained
- ✅ SVM implemented and trained  
- ✅ Random Forest implemented and trained
- ✅ Gradient Boosting implemented and trained
- ✅ All four models evaluated with comprehensive metrics
- ✅ Model comparison performed
- ✅ Visualizations generated
- ✅ **Bonus requirement met:** More than three algorithms compared!

The code is modular, well-documented, and ready for extension with hyperparameter tuning or additional enhancements.
