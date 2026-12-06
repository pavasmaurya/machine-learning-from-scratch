import numpy as np
import pandas as pd
import os
import sys
import matplotlib.pyplot as plt
from neural_network import *

train_path = sys.argv[1]
test_path = sys.argv[2]
output_folder = sys.argv[3]
#Path to pretrained consonant model weights (from part d)
pretrained_path = os.path.join(output_folder, "model_weights.npz")

X_train, y_train = load_images_from_folder(train_path, start_label=37, end_label=46, img_shape=(32, 32))
X_test, y_test = load_images_from_folder(test_path, start_label=37, end_label=46, img_shape=(32, 32))

input_dim = X_train.shape[1]  # 3072 = 32x32x3
num_classes = 10
learning_rate = 0.01
batch_size = 32
num_epochs = 20

# Hidden layer units to test
hidden_dims=[512,256,128,64]
all_predictions = []


print("\nTraining from Scratch on Digits Dataset")
scratch_model = NeuralNetwork(hidden_dims=hidden_dims, input_dim=input_dim,
                              num_classes=num_classes, activation='relu')

train_f1s, test_f1s = [], []
for epoch in range(num_epochs):
    scratch_model.train(X_train, y_train, num_epochs=1, learning_rate=learning_rate,
                        batch_size=batch_size, verbose=False)
    
    # Evaluate each epoch
    y_train_pred = scratch_model.predict(X_train)
    y_test_pred = scratch_model.predict(X_test)
    
    _, _, train_f1 = precision_recall_f1(y_train, y_train_pred, num_classes)
    _, _, test_f1 = precision_recall_f1(y_test, y_test_pred, num_classes)
    
    train_f1s.append(train_f1)
    test_f1s.append(test_f1)
    print(f"Epoch {epoch+1}/{num_epochs} → Train F1: {train_f1:.4f} | Test F1: {test_f1:.4f}")
#final preds = scratch_model.predict(X_test)
all_predictions.extend(scratch_model.predict(X_test).tolist())

# Plot F1 curves
plt.figure(figsize=(8,5))
plt.plot(range(1, num_epochs+1), train_f1s, marker='o', label='Train F1')
plt.plot(range(1, num_epochs+1), test_f1s, marker='o', label='Test F1')
plt.title("Training from Scratch: F1 vs num_epochs")
plt.xlabel("num_epochs")
plt.ylabel("F1 Score")
plt.legend()
plt.grid(True)
plt.show()


#TRANSFER LEARNING FROM CONSONANTS TO DIGITS
print("\nTransfer Learning from Consonant Model → Digits Dataset")
transfer_model = NeuralNetwork(hidden_dims=hidden_dims, input_dim=input_dim,
                               num_classes=num_classes, activation='relu')

# Load pretrained weights (except last layer)
transfer_model.load_weights(pretrained_path, exclude_last_layer=True)

transfer_train_f1s, transfer_test_f1s = [], []

for epoch in range(num_epochs):
    transfer_model.train(X_train, y_train, num_epochs=1, learning_rate=learning_rate,
                         batch_size=batch_size, verbose=False, min_delta=5e-3, patience=5)
    
    y_train_pred = transfer_model.predict(X_train)
    y_test_pred = transfer_model.predict(X_test)
    
    _, _, train_f1 = precision_recall_f1(y_train, y_train_pred, num_classes)
    _, _, test_f1 = precision_recall_f1(y_test, y_test_pred, num_classes)
    
    transfer_train_f1s.append(train_f1)
    transfer_test_f1s.append(test_f1)
    print(f"Epoch {epoch+1}/{num_epochs} → Train F1: {train_f1:.4f} | Test F1: {test_f1:.4f}")
#final preds = transfer_model.predict(X_test)
all_predictions.extend(transfer_model.predict(X_test).tolist())

# Plot F1 curves for transfer learning
plt.figure(figsize=(8,5))
plt.plot(range(1, num_epochs+1), transfer_train_f1s, marker='o', label='Train F1 (Transfer)')
plt.plot(range(1, num_epochs+1), transfer_test_f1s, marker='o', label='Test F1 (Transfer)')
plt.title("Transfer Learning: F1 vs num_epochs (Consonant → Digits)")
plt.xlabel("num_epochs")
plt.ylabel("F1 Score")
plt.legend()
plt.grid(True)
plt.show()

# Save predictions for both models
pd.DataFrame({'prediction': all_predictions}).to_csv(
    os.path.join(output_folder, "prediction_f.csv"), index=False)

print("\nSaved predictions and plots for part (f).")



