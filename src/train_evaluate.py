"""
Predictive Maintenance - Real CWRU Dataset Training
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC

from xgboost import XGBClassifier

from imblearn.over_sampling import SMOTE

import joblib

np.random.seed(42)

print("=" * 70)
print("REAL CWRU DATASET - MODEL TRAINING")
print("=" * 70)

# ============================================================
# STEP 1: LOAD DATA
# ============================================================

print("\n[1/7] Loading feature dataset...")

df = pd.read_csv("data/cwru_real_features.csv")

print(df.head())

# ============================================================
# STEP 2: PREPARE FEATURES & LABELS
# ============================================================

print("\n[2/7] Preparing data...")

X = df.drop(columns=['label'])

y = df['label']

# Encode labels
label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

print("\nLabel Mapping:")

for idx, class_name in enumerate(label_encoder.classes_):
    print(f"{class_name} ---> {idx}")

# Save label encoder
joblib.dump(label_encoder, "label_encoder.pkl")

# Handle NaN / inf
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

# Standardization
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, "scaler.pkl")

print("\nScaler saved")

# ============================================================
# STEP 3: TRAIN TEST SPLIT
# ============================================================

print("\n[3/7] Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print(f"Train shape: {X_train.shape}")
print(f"Test shape: {X_test.shape}")

# ============================================================
# STEP 4: HANDLE IMBALANCE
# ============================================================

print("\n[4/7] Applying SMOTE...")

smote = SMOTE(random_state=42)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train,
    y_train
)

print("Balanced dataset created")

# ============================================================
# STEP 5: DEFINE MODELS
# ============================================================

print("\n[5/7] Training models...")

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=2000),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        ),

    "Gradient Boosting":
        GradientBoostingClassifier(
            n_estimators=150,
            random_state=42
        ),

    "SVM":
        SVC(
            kernel='rbf',
            probability=True,
            random_state=42
        ),

    "XGBoost":
        XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric='mlogloss',
            random_state=42
        )
}

results = {}
trained_models = {}

# ============================================================
# STEP 6: TRAIN & EVALUATE
# ============================================================

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train_balanced, y_train_balanced)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average='weighted'
    )

    recall = recall_score(
        y_test,
        y_pred,
        average='weighted'
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average='weighted'
    )

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report:")

    class_names = [str(c) for c in label_encoder.classes_]

    print(classification_report(
        y_test,
        y_pred,
        target_names=class_names
    ))

    results[model_name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': y_pred,
        'cm': confusion_matrix(y_test, y_pred)
    }

    trained_models[model_name] = model

# ============================================================
# STEP 7: BEST MODEL
# ============================================================

print("\n[7/7] Selecting best model...")

best_model_name = max(
    results,
    key=lambda x: results[x]['f1']
)

best_model = trained_models[best_model_name]

print(f"\nBest Model: {best_model_name}")
print(f"Best F1 Score: {results[best_model_name]['f1']:.4f}")

# Save model
joblib.dump(best_model, "best_model.pkl")

print("Best model saved")

# ============================================================
# MODEL COMPARISON
# ============================================================

comparison_df = pd.DataFrame({

    model: {
        'Accuracy': results[model]['accuracy'],
        'Precision': results[model]['precision'],
        'Recall': results[model]['recall'],
        'F1-Score': results[model]['f1']
    }

    for model in results

}).T

print("\nModel Comparison:\n")

print(comparison_df)

comparison_df.to_csv("model_comparison.csv")

# ============================================================
# VISUALIZATION
# ============================================================

# Model comparison plot
plt.figure(figsize=(12, 6))

comparison_df.plot(kind='bar')

plt.title("Model Comparison")
plt.ylabel("Score")
plt.grid(True)

plt.tight_layout()

plt.savefig("model_comparison.png")

print("\nSaved model comparison plot")

# ============================================================
# CONFUSION MATRIX FOR BEST MODEL
# ============================================================

best_cm = results[best_model_name]['cm']

plt.figure(figsize=(10, 8))

sns.heatmap(
    best_cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.title(f"Confusion Matrix - {best_model_name}")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("best_confusion_matrix.png")

print("Saved confusion matrix")

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

if best_model_name in ['Random Forest', 'XGBoost']:

    print("\nExtracting feature importance...")

    importance = pd.DataFrame({

        'Feature': X[0],
        'Importance': best_model.feature_importances_

    })

    importance = importance.sort_values(
        'Importance',
        ascending=False
    )

    print("\nTop 15 Features:\n")

    print(importance.head(15))

    importance.to_csv(
        "feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 8))

    top_features = importance.head(15)

    plt.barh(
        top_features['Feature'],
        top_features['Importance']
    )

    plt.gca().invert_yaxis()

    plt.title("Top 15 Important Features")

    plt.tight_layout()

    plt.savefig("feature_importance.png")

    print("Saved feature importance plot")

print("\n" + "=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)