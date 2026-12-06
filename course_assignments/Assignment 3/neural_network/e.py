import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from neural_network import load_images_from_folder

train_root = sys.argv[1]  
test_root = sys.argv[2]  
output_folder = sys.argv[3]  

X_train, y_train = load_images_from_folder(train_root, start_label=1, end_label=36, img_shape=(32, 32))
X_test, y_test = load_images_from_folder(test_root, start_label=1, end_label=36, img_shape=(32, 32))

hidden_dims_list= [[512,],[512, 256],[512, 256, 128],[512, 256, 128, 64]]
lr = 0.01
batch_size = 32
max_iter = 200 
tol = 1e-4 

metrics_summary = []
avg_f1_train = []
avg_f1_test = []
all_predictions = []

best_f1 = -1
best_hidden_dims = None
best_model = None

for hidden_dims in hidden_dims_list:
    print(f"\nTraining MLP with architecture {hidden_dims} ...")

    model = MLPClassifier(
        hidden_layer_sizes=tuple(hidden_dims),
        activation='relu',
        solver='sgd',
        alpha=0,
        batch_size=batch_size,
        learning_rate='constant',
        learning_rate_init=lr,
        max_iter=max_iter,
        tol=tol,
        random_state=42,
        verbose=False,
    )

    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    # Store test predictions
    all_predictions.extend(y_test_pred.tolist())

    # Compute metrics
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    train_prec = precision_score(y_train, y_train_pred, average='macro', zero_division=0)
    train_rec = recall_score(y_train, y_train_pred, average='macro', zero_division=0)
    train_f1 = f1_score(y_train, y_train_pred, average='macro', zero_division=0)

    test_prec = precision_score(y_test, y_test_pred, average='macro', zero_division=0)
    test_rec = recall_score(y_test, y_test_pred, average='macro', zero_division=0)
    test_f1 = f1_score(y_test, y_test_pred, average='macro', zero_division=0)

    metrics_summary.append({
        'architecture': hidden_dims,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'train_precision': train_prec,
        'test_precision': test_prec,
        'train_recall': train_rec,
        'test_recall': test_rec,
        'train_f1': train_f1,
        'test_f1': test_f1
    })

    avg_f1_train.append(train_f1)
    avg_f1_test.append(test_f1)

    print(f"Train Accuracy: {train_acc:.4f} | Precision: {train_prec:.4f} | Recall: {train_rec:.4f} | F1: {train_f1:.4f}")
    print(f"Test  Accuracy: {test_acc:.4f} | Precision: {test_prec:.4f} | Recall: {test_rec:.4f} | F1: {test_f1:.4f}")

    if test_f1 > best_f1:
        best_f1 = test_f1
        best_hidden_dims= hidden_dims
        best_model = model

# Plot: Average F1 vs Network Depth
depths = [len(a) for a in hidden_dims_list]

plt.figure(figsize=(7, 5))
plt.plot(depths, avg_f1_train, marker='o', label='Train F1')
plt.plot(depths, avg_f1_test, marker='o', label='Test F1')
plt.xlabel("Network Depth (Number of Hidden Layers)")
plt.ylabel("Average F1 Score (Macro)")
plt.title("Average F1 vs Network Depth (MLPClassifier)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# Save predictions for all models concatenated
out_path = os.path.join(output_folder, "prediction_e.csv")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
pd.DataFrame({'prediction': all_predictions}).to_csv(out_path, index=False)

print(f"Best Architecture: {best_hidden_dims} | Best Test F1: {best_f1:.4f}")
print(f"\nSaved concatenated predictions from ALL models to: {out_path}")
