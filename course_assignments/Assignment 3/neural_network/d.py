import numpy as np
import pandas as pd
import os
import sys
import matplotlib.pyplot as plt
from neural_network import *

train_path = sys.argv[1]
test_path = sys.argv[2]
output_folder = sys.argv[3]

X_train, y_train = load_images_from_folder(train_path, start_label=1, end_label=36, img_shape=(32, 32))
X_test, y_test = load_images_from_folder(test_path, start_label=1, end_label=36, img_shape=(32, 32))

input_dim = X_train.shape[1]  # 3072 = 32x32x3
num_classes = 36
learning_rate = 0.01
batch_size = 32
num_epochs = 200

# Hidden layer units to test
hidden_dims_list = [[512],[512,256],[512,256,128],[512,256,128,64]]
network_depth=[i for i in range(1,5)]

# Store results
results = []
avg_f1_train = []
avg_f1_test = []
best_fl=-1
best_model=None
all_predictions = []

for hidden_dims in hidden_dims_list:
    # Initialize neural network
    nn_model = NeuralNetwork(
        hidden_dims=hidden_dims,
        input_dim=input_dim,
        num_classes=num_classes,
        activation='relu',
        update_rule='sgd'
    )

    # Train model
    nn_model.train(X_train, y_train, num_epochs=num_epochs,
                   learning_rate=learning_rate, batch_size=batch_size, verbose=True)

    # Predictions
    y_train_pred = nn_model.predict(X_train)
    y_test_pred = nn_model.predict(X_test)
    #store test predictions
    all_predictions.extend(y_test_pred.tolist())

    # Compute metrics
    train_acc = accuracy(y_train, y_train_pred)
    test_acc = accuracy(y_test, y_test_pred)

    train_prec, train_rec, train_f1 = precision_recall_f1(y_train, y_train_pred, num_classes=num_classes)
    test_prec, test_rec, test_f1 = precision_recall_f1(y_test, y_test_pred, num_classes=num_classes)

    avg_f1_train.append(train_f1)
    avg_f1_test.append(test_f1)

    results.append({
        "Hidden Units": hidden_dims,
        "Train Accuracy": train_acc,
        "Test Accuracy": test_acc,
        "Train Precision": train_prec,
        "Train Recall": train_rec,
        "Train F1": train_f1,
        "Test Precision": test_prec,
        "Test Recall": test_rec,
        "Test F1": test_f1
    })

    print(f"Hidden Units = {hidden_dims}")
    print(f"Train Accuracy : {train_acc:.4f}")
    print(f"Test Accuracy  : {test_acc:.4f}")
    print(f"Train → Precision: {train_prec:.4f}, Recall: {train_rec:.4f}, F1: {train_f1:.4f}")
    print(f"Test  → Precision: {test_prec:.4f}, Recall: {test_rec:.4f}, F1: {test_f1:.4f}")
    if test_f1>best_fl:
        best_fl=test_f1
        best_model=nn_model
    if hidden_dims==[512,256,128,64]:
        #save weights for this model
        weights_path =  os.path.join(output_folder, "model_weights.npz")
        nn_model.save_weights(weights_path)
        print(f"\nSaved model weights to: {weights_path}")



# Plot: Average F1 vs Hidden Units
plt.figure(figsize=(8, 5))
plt.plot(network_depth, avg_f1_train, marker='o', label='Train F1 Score')
plt.plot(network_depth, avg_f1_test, marker='o', label='Test F1 Score')
plt.title("Average F1 Score vs Hidden Layer Size")
plt.xlabel("Number of Hidden Layers")
plt.ylabel("Average F1 Score")
plt.legend()
plt.grid(True)
plt.show()


# Save Predictions (test data)
# Pick best model based on highest test F1
best_idx = int(np.argmax(avg_f1_test))
best_units = hidden_dims_list[best_idx]
print(f"\nBest Model: Hidden Units = {best_units} (Test F1 = {avg_f1_test[best_idx]:.4f})")

# Predict on test set and save
out_path = os.path.join(output_folder, "prediction_d.csv")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
pd.DataFrame({'prediction': all_predictions}).to_csv(out_path, index=False)

print(f"\nSaved concatenated predictions from ALL models to: {out_path}")

