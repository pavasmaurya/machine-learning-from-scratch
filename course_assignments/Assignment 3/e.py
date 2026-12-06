import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from decision_tree import one_hot_encode
from sklearn.tree import DecisionTreeClassifier
import sys
import os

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

#one hot encoding
X_train, X_val, X_test = one_hot_encode(X_train, X_val, X_test)

# (i) Vary max_depth in {15, 25, 35, 45}
depths = [15, 25, 35, 45]
train_accs, val_accs, test_accs = [], [], []

for depth in depths:
    model_dt= DecisionTreeClassifier(criterion='entropy', max_depth=depth, random_state=42)
    model_dt.fit(X_train, y_train)

    train_accs.append(model_dt.score(X_train, y_train))
    val_accs.append(model_dt.score(X_val, y_val))
    test_accs.append(model_dt.score(X_test, y_test))

    print(f"Depth={depth:2d} | Train={train_accs[-1]:.4f} | Val={val_accs[-1]:.4f} | Test={test_accs[-1]:.4f}")

# Plot accuracies vs max_depth
plt.figure(figsize=(8,5))
plt.plot(depths, train_accs, marker='o', label='Train Accuracy')
plt.plot(depths, val_accs, marker='o', label='Validation Accuracy')
plt.plot(depths, test_accs, marker='o', label='Test Accuracy')
plt.title('Scikit-learn Decision Tree: Accuracy vs Max Depth')
plt.xlabel('Max Depth')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Select best depth
best_depth_idx = np.argmax(val_accs)
best_depth = depths[best_depth_idx]
print(f"\nBest depth based on validation accuracy: {best_depth} (Val Acc={val_accs[best_depth_idx]:.4f})")

# (ii) Vary ccp_alpha in {0.0, 0.0001, 0.0003, 0.0005}
ccp_alphas = [0.0, 0.0001, 0.0003, 0.0005]
train_accs_alpha, val_accs_alpha, test_accs_alpha = [], [], []

for alpha in ccp_alphas:
    model_dt = DecisionTreeClassifier(criterion='entropy', ccp_alpha=alpha, random_state=42)
    model_dt.fit(X_train, y_train)

    train_accs_alpha.append(model_dt.score(X_train, y_train))
    val_accs_alpha.append(model_dt.score(X_val, y_val))
    test_accs_alpha.append(model_dt.score(X_test, y_test))

    print(f"Alpha={alpha:.4f} | Train={train_accs_alpha[-1]:.4f} | Val={val_accs_alpha[-1]:.4f} | Test={test_accs_alpha[-1]:.4f}")

# Plot accuracies vs ccp_alpha
plt.figure(figsize=(8,5))
plt.plot(ccp_alphas, train_accs_alpha, marker='o', label='Train Accuracy')
plt.plot(ccp_alphas, val_accs_alpha, marker='o', label='Validation Accuracy')
plt.plot(ccp_alphas, test_accs_alpha, marker='o', label='Test Accuracy')
plt.title('Scikit-learn Decision Tree: Accuracy vs CCP Alpha')
plt.xlabel('CCP Alpha')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Select best alpha
best_alpha_idx = np.argmax(val_accs_alpha)
best_alpha = ccp_alphas[best_alpha_idx]
print(f"\nBest alpha based on validation accuracy: {best_alpha} (Val Acc={val_accs_alpha[best_alpha_idx]:.4f})")


# Compare final models and save predictions
final_model = DecisionTreeClassifier(criterion='entropy', ccp_alpha=best_alpha, random_state=42)
final_model.fit(X_train, y_train)
preds = final_model.predict(X_test)

os.makedirs(os.path.dirname(output_path), exist_ok=True)
pd.DataFrame({'result': preds}).to_csv(output_path, index=False)

print(f"\nSaved predictions to: {output_path}")
