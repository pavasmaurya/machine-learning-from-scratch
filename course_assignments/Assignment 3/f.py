import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import sys
import os
from decision_tree import one_hot_encode

train_path = sys.argv[1]
val_path = sys.argv[2]
test_path = sys.argv[3]
output_path = sys.argv[4]

train_df = pd.read_csv(train_path)
val_df = pd.read_csv(val_path)
test_df = pd.read_csv(test_path)

for df in [train_df, val_df, test_df]:
    if 'unnamed' in df.columns[0].lower():
        df.drop(columns=[df.columns[0]], inplace=True)

y_train = train_df['result']
X_train = train_df.drop(columns=['result'])
y_val = val_df['result']
X_val = val_df.drop(columns=['result'])
y_test = test_df['result']
X_test = test_df.drop(columns=['result'])

# One hot encoding
X_train, X_val, X_test = one_hot_encode(X_train, X_val, X_test)

# Combine train and validation for GridSearchCV
X_combined = pd.concat([X_train, X_val], axis=0)
y_combined = pd.concat([y_train, y_val], axis=0)

# Random Forest Grid Search
param_grid = {
    'n_estimators': [50, 150, 250, 350],
    'max_features': [0.1, 0.3, 0.5, 0.7, 0.9],
    'min_samples_split': [2, 4, 6, 8, 10],
}

model_rf = RandomForestClassifier(
    criterion='entropy',
    oob_score=True,   # enables out-of-bag accuracy
    bootstrap=True,
    random_state=42,
    n_jobs=-1         # parallelize
)

grid_search = GridSearchCV(
    estimator=model_rf,
    param_grid=param_grid,
    scoring='accuracy',
    cv=3,
    n_jobs=-1,
    verbose=1
)

print("\nRunning Grid Search for Random Forest...")
grid_search.fit(X_combined, y_combined)

# Best model and parameters
best_params = grid_search.best_params_
best_rf = grid_search.best_estimator_

print(f"\nBest Parameters: {best_params}")
print(f"Best Cross-Validation Accuracy: {grid_search.best_score_:.4f}")

# Evaluate on Train, Validation, and Test Sets
train_acc = best_rf.score(X_train, y_train)
val_acc = best_rf.score(X_val, y_val)
test_acc = best_rf.score(X_test, y_test)
oob_acc = best_rf.oob_score_

print(f"\nAccuracies for Optimal Random Forest:")
print(f"→ Train Accuracy       : {train_acc:.4f}")
print(f"→ OOB Accuracy          : {oob_acc:.4f}")
print(f"→ Validation Accuracy   : {val_acc:.4f}")
print(f"→ Test Accuracy         : {test_acc:.4f}")

# Save Predictions on Test Data
preds = best_rf.predict(X_test)

os.makedirs(os.path.dirname(output_path), exist_ok=True)
pd.DataFrame({'result': preds}).to_csv(output_path, index=False)

print(f"\nSaved predictions to: {output_path}")
