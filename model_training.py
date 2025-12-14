"""
Step 3: Model Implementation & Training
Implements three classification algorithms for bank marketing prediction:
1. Decision Tree
2. Support Vector Machine (SVM)
3. Ensemble Method (Random Forest)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    confusion_matrix, 
    classification_report, 
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


def load_and_preprocess_data(file_path='bank-full.csv'):
    """
    Load and preprocess the bank marketing dataset.
    Returns: X_train, X_test, y_train, y_test
    """
    # Load Data
    df = pd.read_csv(file_path, sep=';')
    print("Data loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
    # Convert target variable 'y' (yes/no) to 1/0
    le = LabelEncoder()
    df['y'] = le.fit_transform(df['y'])
    
    # Define feature types
    numeric_cols = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
    categorical_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 
                       'contact', 'month', 'poutcome']
    
    # One-Hot Encoding for categorical variables
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    print(f"One-Hot Encoding complete. Total features: {df_encoded.shape[1]}")
    
    # Separate features and target
    X = df_encoded.drop('y', axis=1)
    y = df_encoded['y']
    
    # Display class distribution
    print(f"\nClass Distribution:")
    print(f"No (0): {(y == 0).sum()} ({(y == 0).sum() / len(y) * 100:.2f}%)")
    print(f"Yes (1): {(y == 1).sum()} ({(y == 1).sum() / len(y) * 100:.2f}%)")
    
    # Train/Test Split (80/20) with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {X_train.shape}")
    print(f"Testing set size: {X_test.shape}")
    
    # Feature Scaling (fit on training, transform both)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Feature scaling complete.\n")
    
    return X_train_scaled, X_test_scaled, y_train, y_test


def train_decision_tree(X_train, y_train):
    """
    Train a Decision Tree classifier.
    """
    print("=" * 60)
    print("TRAINING MODEL 1: Decision Tree")
    print("=" * 60)
    
    dt_model = DecisionTreeClassifier(
        random_state=42,
        max_depth=10,  # Prevent overfitting
        min_samples_split=20,
        min_samples_leaf=10
    )
    
    dt_model.fit(X_train, y_train)
    print("Decision Tree training complete!")
    
    return dt_model


def train_svm(X_train, y_train):
    """
    Train a Support Vector Machine classifier.
    """
    print("\n" + "=" * 60)
    print("TRAINING MODEL 2: Support Vector Machine (SVM)")
    print("=" * 60)
    
    svm_model = SVC(
        kernel='rbf',  # Radial Basis Function kernel
        C=1.0,
        gamma='scale',
        probability=True,  # Enable probability estimates for ROC-AUC
        random_state=42
    )
    
    svm_model.fit(X_train, y_train)
    print("SVM training complete!")
    
    return svm_model


def train_random_forest(X_train, y_train):
    """
    Train a Random Forest ensemble classifier.
    """
    print("\n" + "=" * 60)
    print("TRAINING MODEL 3: Random Forest (Ensemble Method)")
    print("=" * 60)
    
    rf_model = RandomForestClassifier(
        n_estimators=100,  # Number of trees
        max_depth=15,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1  # Use all available cores
    )
    
    rf_model.fit(X_train, y_train)
    print("Random Forest training complete!")
    
    return rf_model


def train_gradient_boosting(X_train, y_train):
    """
    Train a Gradient Boosting ensemble classifier.
    """
    print("\n" + "=" * 60)
    print("TRAINING MODEL 4: Gradient Boosting (Ensemble Method)")
    print("=" * 60)
    
    gb_model = GradientBoostingClassifier(
        n_estimators=100,  # Number of boosting stages
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=42
    )
    
    gb_model.fit(X_train, y_train)
    print("Gradient Boosting training complete!")
    
    return gb_model


def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluate a trained model and display comprehensive metrics.
    """
    print("\n" + "=" * 60)
    print(f"EVALUATING: {model_name}")
    print("=" * 60)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Get probability predictions for ROC-AUC (if available)
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_pred_proba = model.decision_function(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    # Display metrics
    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No', 'Yes']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(f"              Predicted No  Predicted Yes")
    print(f"Actual No     {cm[0][0]:>12}  {cm[0][1]:>13}")
    print(f"Actual Yes    {cm[1][0]:>12}  {cm[1][1]:>13}")
    
    return {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }


def compare_models(results):
    """
    Compare all models and display summary.
    """
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    
    comparison_df = pd.DataFrame([
        {
            'Model': r['model_name'],
            'Accuracy': f"{r['accuracy']:.4f}",
            'Precision': f"{r['precision']:.4f}",
            'Recall': f"{r['recall']:.4f}",
            'F1-Score': f"{r['f1_score']:.4f}",
            'ROC-AUC': f"{r['roc_auc']:.4f}"
        }
        for r in results
    ])
    
    print("\n" + comparison_df.to_string(index=False))
    
    # Determine best model by F1-Score (good balance for imbalanced data)
    best_model_idx = max(range(len(results)), key=lambda i: results[i]['f1_score'])
    best_model = results[best_model_idx]
    
    print("\n" + "=" * 60)
    print(f"BEST MODEL: {best_model['model_name']}")
    print(f"F1-Score: {best_model['f1_score']:.4f}")
    print(f"ROC-AUC: {best_model['roc_auc']:.4f}")
    print("=" * 60)
    
    return comparison_df


def plot_roc_curves(results, y_test):
    """
    Plot ROC curves for all models.
    """
    plt.figure(figsize=(10, 8))
    
    for result in results:
        fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
        plt.plot(fpr, tpr, label=f"{result['model_name']} (AUC = {result['roc_auc']:.4f})")
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Model Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    print("\nROC curves saved to 'roc_curves.png'")
    plt.close()


def plot_confusion_matrices(results):
    """
    Plot confusion matrices for all models.
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    
    for idx, result in enumerate(results):
        sns.heatmap(
            result['confusion_matrix'], 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            ax=axes[idx],
            xticklabels=['No', 'Yes'],
            yticklabels=['No', 'Yes']
        )
        axes[idx].set_title(f"{result['model_name']}")
        axes[idx].set_ylabel('Actual')
        axes[idx].set_xlabel('Predicted')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("Confusion matrices saved to 'confusion_matrices.png'")
    plt.close()


def main():
    """
    Main execution function.
    """
    print("=" * 60)
    print("BANK MARKETING TERM DEPOSIT PREDICTION")
    print("Step 3: Model Implementation & Training")
    print("=" * 60)
    
    # Load and preprocess data
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    # Train all four models
    dt_model = train_decision_tree(X_train, y_train)
    svm_model = train_svm(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    gb_model = train_gradient_boosting(X_train, y_train)
    
    # Evaluate all models
    results = []
    results.append(evaluate_model(dt_model, X_test, y_test, "Decision Tree"))
    results.append(evaluate_model(svm_model, X_test, y_test, "SVM"))
    results.append(evaluate_model(rf_model, X_test, y_test, "Random Forest"))
    results.append(evaluate_model(gb_model, X_test, y_test, "Gradient Boosting"))
    
    # Compare models
    comparison_df = compare_models(results)
    
    # Generate visualizations
    plot_roc_curves(results, y_test)
    plot_confusion_matrices(results)
    
    print("\n" + "=" * 60)
    print("STEP 3 COMPLETE!")
    print("All models have been trained and evaluated.")
    print("=" * 60)
    
    return results, comparison_df


if __name__ == "__main__":
    results, comparison_df = main()
