import matplotlib.pyplot as plt
import os
import numpy as np
import math
from sklearn.model_selection import KFold
import seaborn as sns

def confusion_matrix(y_true, y_pred, num_classes):
    cm=np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(y_true, y_pred):
        cm[true, pred] += 1  # assuming classes are 0-indexed
    return cm


def accuracy(y_true, y_pred):
    return np.mean(np.array(y_true) == np.array(y_pred))

def count_support_vectors(model, total_samples):
    if hasattr(model, "model"):  # custom wrapper case
        inner_model = model.model
    else:
        inner_model = model

    n_sv = len(inner_model.support_vectors_)
    percent = (n_sv / total_samples) * 100
    print(f"Support Vectors: {n_sv} ({percent:.2f}%) of training samples")
    return n_sv, percent



def _unwrap_model(model):
    """Helper to unwrap custom wrapper and return inner sklearn model."""
    if hasattr(model, "model"):  # custom wrapper
        return model.model
    return model

def plot_top5_support_vectors(model, image_shape=(32, 32, 3)):
    """Plot top 5 support vectors based on alpha magnitude."""
    inner_model = _unwrap_model(model)

    # Try to extract support vectors and coefficients (alphas)
    if hasattr(inner_model, "support_vectors_"):
        X_sv = inner_model.support_vectors_
    elif hasattr(inner_model, "support_vectors"):
        X_sv = inner_model.support_vectors
    else:
        print("This model does not expose support vectors.")
        return

    # Try to extract alpha (dual coefficients)
    if hasattr(inner_model, "dual_coef_"):
        alpha_vals = np.abs(inner_model.dual_coef_).flatten()
    elif hasattr(model, "support_alpha"):
        alpha_vals = np.abs(model.support_alpha)
    else:
        print("No alpha/dual coefficients found.")
        return

    # Pick top 5 by alpha magnitude
    top5_idx = np.argsort(-alpha_vals)[:5]
    top5_images = X_sv[top5_idx].reshape(-1, *image_shape)

    plt.figure(figsize=(10, 2))
    for i, img in enumerate(top5_images):
        plt.subplot(1, 5, i + 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"α={alpha_vals[top5_idx[i]]:.2f}")
    plt.suptitle("Top 5 Support Vectors")
    plt.show()


def plot_weight_vector(model, image_shape=(32, 32, 3)):
    """Visualize linear SVM weight vector as an image."""
    inner_model = _unwrap_model(model)

    # Case 1: Custom implementation with .w
    if hasattr(model, "w") and model.w is not None:
        w = model.w

    # Case 2: sklearn LinearSVC or linear kernel SVC
    elif hasattr(inner_model, "coef_"):
        w = inner_model.coef_.flatten()

    else:
        print("Weight vector not defined (nonlinear kernel).")
        return

    w_img = w.reshape(image_shape)
    w_img = (w_img - w_img.min()) / (w_img.max() - w_img.min())

    plt.figure(figsize=(3, 3))
    plt.imshow(w_img)
    plt.axis('off')
    plt.title("Weight Vector (w)")
    plt.show()


def k_fold_cross_validation(model_class, X_train, y_train, X_test, y_test, C_values, 
                            kernel='gaussian', gamma=0.001, k=5):
    """
    Args:
        model_class: Class of the model (e.g., MultiClassSVM_Sklearn)
        X_train, y_train: Training data
        X_test, y_test: Test data
        C_values: list of C values to evaluate
        kernel: kernel type ('linear' or 'gaussian')
        gamma: kernel parameter for gaussian
        k: number of folds (default = 5)

    Returns:
        results: dict with keys 'C', 'cv_accuracy', 'test_accuracy'
    """
    results = {'C': [], 'cv_accuracy': [], 'test_accuracy': []}

    kf = KFold(n_splits=k, shuffle=True, random_state=42)

    for C in C_values:
        cv_scores = []

        # Perform k-fold CV
        for train_idx, val_idx in kf.split(X_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]

            model = model_class()
            model.fit(X_tr, y_tr, kernel=kernel, C=C, gamma=gamma)

            y_val_pred = model.predict(X_val)
            cv_scores.append(accuracy(y_val, y_val_pred))

        avg_cv_acc = np.mean(cv_scores)

        # Evaluate on test set
        final_model = model_class()
        final_model.fit(X_train, y_train, kernel=kernel, C=C, gamma=gamma)
        y_test_pred = final_model.predict(X_test)
        test_acc = accuracy(y_test, y_test_pred)

        # Store results
        results['C'].append(C)
        results['cv_accuracy'].append(avg_cv_acc)
        results['test_accuracy'].append(test_acc)

        print(f"C={C} | CV Acc={avg_cv_acc:.4f} | Test Acc={test_acc:.4f}")

    return results

def evaluate_and_visualize(y_pred, y_test,X_test,title_prefix=""):
    """
    Evaluate a model, draw confusion matrix, and visualize misclassified samples.

    Args:
        model: trained model with .predict()
        X_test: np.array (N, D)
        y_test: np.array (N,)
        title_prefix: string to prepend to plots (e.g., "CVXOPT" or "LIBSVM")
    """

    # Confusion Matrix
    num_classes = len(np.unique(y_test))
    cm = confusion_matrix(y_test, y_pred,num_classes)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title("Confusion Matrix" + (f" - {title_prefix}" if title_prefix else ""))
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.show()

    # Identify misclassified indices
    misclassified_idx = np.where(y_pred != y_test)[0]
    print(f"Total misclassified samples: {len(misclassified_idx)}")

    if len(misclassified_idx) == 0:
        print("No misclassifications to visualize.")
        return

    # Pick 10 examples (or less if fewer)
    sample_idx = np.random.choice(misclassified_idx, size=min(10, len(misclassified_idx)), replace=False)

    # Visualize misclassified samples
    plt.figure(figsize=(15, 6))
    for i, idx in enumerate(sample_idx):
        img = X_test[idx].reshape(32, 32, 3)
        true_label = y_test[idx]
        pred_label = y_pred[idx]

        plt.subplot(2, 5, i+1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"T:{true_label} | P:{pred_label}")

    plt.suptitle(f"{title_prefix} - 10 Misclassified Examples", fontsize=14)
    plt.tight_layout()
    plt.show()

    return cm, sample_idx
