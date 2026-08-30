# Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("IMPROVED STUDENT SUCCESS PREDICTION MODEL")
print("="*70)

# Load dataset from CSV file
df = pd.read_csv('student_data.csv')
print("\n1. INITIAL DATA LOADING")
print("-"*70)
print(f"Total samples loaded: {len(df)}")
print("\nFirst 5 rows:")
print(df.head())

# Data Cleaning - Remove extreme outliers
print("\n2. DATA CLEANING")
print("-"*70)
initial_count = len(df)

# Remove records with extremely low attendance (likely data errors)
df = df[df['attendance'] >= 50]  # Remove attendance < 50%

# Remove the 0% attendance outlier
df = df[df['attendance'] > 0]

cleaned_count = len(df)
removed_count = initial_count - cleaned_count

print(f"Records removed: {removed_count}")
print(f"Records remaining: {cleaned_count}")
print(f"Removal rate: {(removed_count/initial_count)*100:.1f}%")

# Check class distribution
print("\nClass Distribution (After Cleaning):")
print(df['passed'].value_counts())
print(f"Pass rate: {(df['passed'].sum()/len(df))*100:.1f}%")
print(f"Fail rate: {((1-df['passed']).sum()/len(df))*100:.1f}%")

# Feature Engineering - Create more meaningful features
print("\n3. FEATURE ENGINEERING")
print("-"*70)

# Create interaction features
df['study_attendance'] = df['study_hours'] * (df['attendance'] / 100)
df['sleep_quality'] = df['sleep_hours'].apply(lambda x: 1 if 6 <= x <= 8 else 0)
df['high_attendance'] = (df['attendance'] >= 90).astype(int)
df['low_study'] = (df['study_hours'] <= 2).astype(int)

print("New features created:")
print("  - study_attendance: Study hours weighted by attendance")
print("  - sleep_quality: Binary (1 if 6-8 hours sleep, 0 otherwise)")
print("  - high_attendance: Binary (1 if attendance >= 90%, 0 otherwise)")
print("  - low_study: Binary (1 if study hours <= 2, 0 otherwise)")

# Define features and target
feature_cols = ['study_hours', 'sleep_hours', 'attendance',
                'study_attendance', 'sleep_quality', 'high_attendance', 'low_study']
X = df[feature_cols]
y = df['passed']

print("\nDataset Statistics (Cleaned):")
print(df[['study_hours', 'sleep_hours', 'attendance', 'passed']].describe())

# Split the data with stratification to maintain class balance
print("\n4. TRAIN-TEST SPLIT")
print("-"*70)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Training pass rate: {(y_train.sum()/len(y_train))*100:.1f}%")
print(f"Testing pass rate: {(y_test.sum()/len(y_test))*100:.1f}%")

# Apply SMOTE to balance the training data
print("\n5. ADDRESSING CLASS IMBALANCE (SMOTE)")
print("-"*70)
print("Original training class distribution:")
print(f"  Passed: {y_train.sum()}")
print(f"  Failed: {len(y_train) - y_train.sum()}")

smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print("\nBalanced training class distribution:")
print(f"  Passed: {y_train_balanced.sum()}")
print(f"  Failed: {len(y_train_balanced) - y_train_balanced.sum()}")
print(f"New training samples: {len(X_train_balanced)}")

# Train model with class weights for additional emphasis on minority class
print("\n6. MODEL TRAINING")
print("-"*70)
model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
model.fit(X_train_balanced, y_train_balanced)
print("✓ Model trained successfully with balanced data")

# Make predictions
print("\n7. PREDICTIONS AND EVALUATION")
print("-"*70)
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
try:
    auc_score = roc_auc_score(y_test, y_pred_proba)
except:
    auc_score = None

print(f"Model Accuracy: {accuracy:.2%}")
if auc_score:
    print(f"AUC-ROC Score: {auc_score:.2%}")

# Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"                Predicted")
print(f"              Fail    Pass")
print(f"Actual Fail    {cm[0][0]:3d}     {cm[0][1]:3d}")
print(f"       Pass    {cm[1][0]:3d}     {cm[1][1]:3d}")

# Detailed Classification Report
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Failed', 'Passed']))

# Calculate specific metrics for failing students
from sklearn.metrics import recall_score, precision_score, f1_score

recall_fail = recall_score(y_test, y_pred, pos_label=0)
precision_fail = precision_score(y_test, y_pred, pos_label=0, zero_division=0)
f1_fail = f1_score(y_test, y_pred, pos_label=0, zero_division=0)

print("\n⚠️  CRITICAL METRICS (Focus on At-Risk Students):")
print(f"Recall for Failing Students: {recall_fail:.2%}")
print(f"  → Model correctly identified {recall_fail:.1%} of students who failed")
print(f"Precision for Failing Students: {precision_fail:.2%}")
print(f"  → {precision_fail:.1%} of students flagged as at-risk actually failed")
print(f"F1-Score for Failing Students: {f1_fail:.2%}")

# Feature Importance
print("\n8. FEATURE IMPORTANCE")
print("-"*70)
feature_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Coefficient': model.coef_[0]
}).sort_values('Coefficient', key=abs, ascending=False)

print("\nFeature Coefficients (sorted by importance):")
for _, row in feature_importance.iterrows():
    direction = "↑ Increases" if row['Coefficient'] > 0 else "↓ Decreases"
    print(f"  {row['Feature']:20s}: {row['Coefficient']:7.4f}  {direction} pass probability")

# Test on new students
print("\n9. TESTING NEW STUDENT PREDICTIONS")
print("="*70)

test_cases = [
    {'study_hours': 5, 'sleep_hours': 6, 'attendance': 80, 'name': 'Average Student'},
    {'study_hours': 2, 'sleep_hours': 8, 'attendance': 55, 'name': 'Low Attendance Risk'},
    {'study_hours': 7, 'sleep_hours': 7, 'attendance': 95, 'name': 'High Performer'},
    {'study_hours': 2, 'sleep_hours': 5, 'attendance': 65, 'name': 'Multiple Risk Factors'}
]

for i, case in enumerate(test_cases, 1):
    # Create features for new student
    new_student = pd.DataFrame([{
        'study_hours': case['study_hours'],
        'sleep_hours': case['sleep_hours'],
        'attendance': case['attendance'],
        'study_attendance': case['study_hours'] * (case['attendance'] / 100),
        'sleep_quality': 1 if 6 <= case['sleep_hours'] <= 8 else 0,
        'high_attendance': 1 if case['attendance'] >= 90 else 0,
        'low_study': 1 if case['study_hours'] <= 2 else 0
    }])
   
    prediction = model.predict(new_student)
    probability = model.predict_proba(new_student)[0]
   
    print(f"\n{'='*70}")
    print(f"Student {i}: {case['name']}")
    print(f"{'='*70}")
    print(f"  Study Hours: {case['study_hours']} | Sleep Hours: {case['sleep_hours']} | Attendance: {case['attendance']}%")
    print(f"  Prediction: {'✓ PASS' if prediction[0] == 1 else '✗ FAIL'}")
    print(f"  Confidence: {max(probability):.1%}")
    print(f"  Pass Probability: {probability[1]:.1%}")
    print(f"  Fail Probability: {probability[0]:.1%}")
   
    if prediction[0] == 0:
        print(f"  ⚠️  RECOMMENDATION: Immediate intervention needed!")

# Summary
print("\n" + "="*70)
print("MODEL SUMMARY")
print("="*70)
print(f"✓ Data cleaned: {removed_count} outliers removed")
print(f"✓ Class imbalance addressed: SMOTE applied")
print(f"✓ Feature engineering: {len(feature_cols)} features used")
print(f"✓ Overall accuracy: {accuracy:.1%}")
print(f"✓ At-risk student detection rate: {recall_fail:.1%}")
print(f"✓ Model trained on {len(X_train_balanced)} balanced samples")
print("="*70)
