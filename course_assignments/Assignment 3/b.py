import numpy as np
import pandas as pd
from decision_tree import DecisionTree, one_hot_encode
import sys
import matplotlib.pyplot as plt
import os

train_path=sys.argv[1]
val_path=sys.argv[2]
test_path=sys.argv[3]
output_path=sys.argv[4]

train_df=pd.read_csv(train_path)
val_df=pd.read_csv(val_path)
test_df=pd.read_csv(test_path)

for df in [train_df,val_df,test_df]:
    if 'unnamed' in df.columns[0].lower():
        df.drop(columns=[df.columns[0]],axis=1,inplace=True)

y_train=train_df['result']
X_train=train_df.drop(columns=['result'])

y_test=test_df['result']
X_test=test_df.drop(columns=['result'])

y_val=val_df['result']
X_val=val_df.drop(columns=['result'])

#one hot encoding
X_train, X_val, X_test = one_hot_encode(X_train, X_val, X_test)
#uncomment to see the new columns after one hot encoding
# print(X_train.columns)

max_depths=[15,25,35,45]
test_accuracies=[]
train_accuracies=[]
val_accuracies=[]
best_val_acc=0
best_depth=None
best_model=None

for depth in max_depths:
    model = DecisionTree(max_depth=depth)
    model.fit(X_train, y_train)

    train_acc = model.accuracy(X_train, y_train)
    val_acc = model.accuracy(X_val, y_val)
    test_acc = model.accuracy(X_test, y_test)

    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)
    test_accuracies.append(test_acc)

    print(f"Depth={depth:2d} | Train={train_acc:.4f} | Val={val_acc:.4f} | Test={test_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_depth = depth
        best_model = model

# Plot accuracies vs depth
plt.figure(figsize=(8, 5))
plt.plot(max_depths, train_accuracies, marker='o', label='Train Accuracy')
plt.plot(max_depths, val_accuracies, marker='o', label='Validation Accuracy')
plt.plot(max_depths, test_accuracies, marker='o', label='Test Accuracy')
plt.title('Accuracy vs. Max Depth')
plt.xlabel('Max Depth')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"\nBest depth: {best_depth} (Val Acc: {best_val_acc:.4f})")

# Predictions on test set using best model
preds = best_model.predict(X_test)

# Ensure output directory exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Save predictions
out_df = pd.DataFrame({'result': preds})
out_df.to_csv(output_path, index=False)
print(f"\nSaved predictions to: {output_path}")