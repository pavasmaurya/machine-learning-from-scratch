import cvxopt
import numpy as np
from cvxopt import matrix, solvers
from sklearn.svm import SVC
import time
from itertools import combinations

class SupportVectorMachine:
    '''
    Binary Classifier using Support Vector Machine
    '''
    def __init__(self):
        self.alpha = None
        self.support_vectors_ = None
        self.support_labels = None
        self.support_alpha = None
        self.w = None
        self.b = None
        self.kernel_type = None
        self.gamma = None
        self.train_time = None

    def linear_kernel(self, x1, x2):
        return np.dot(x1, x2.T)

    def gaussian_kernel(self, x1, x2, gamma):
        x1_sq = np.sum(x1 ** 2, axis=1).reshape(-1, 1)
        x2_sq = np.sum(x2 ** 2, axis=1).reshape(1, -1)
        l2_norm= x1_sq + x2_sq - 2 * np.dot(x1, x2.T)
        return np.exp(-gamma * l2_norm)

        
    def fit(self, X, y, kernel = 'linear', C = 1.0, gamma = 0.001):
        '''
        Learn the parameters from the given training data
        Classes are 0 or 1
        
        Args:
            X: np.array of shape (N, D) 
                where N is the number of samples and D is the flattened dimension of each image
                
            y: np.array of shape (N,)
                where N is the number of samples and y[i] is the class of the ith sample
                
            kernel: str
                The kernel to be used. Can be 'linear' or 'gaussian'
                
            C: float
                The regularization parameter
                
            gamma: float
                The gamma parameter for gaussian kernel, ignored for linear kernel
        '''
        y = y.astype(float)
        y[y == 0] = -1  # convert 0 labels to -1

        self.kernel_type = kernel
        self.gamma = gamma

        if kernel == 'linear':
            K = self.linear_kernel(X, X)
        elif kernel == 'gaussian':
            K = self.gaussian_kernel(X, X, gamma)
        else:
            raise ValueError("use 'linear' or 'gaussian' kernel")
        start = time.time()
        N = X.shape[0]
        P = matrix(np.outer(y, y) * K)
        q = matrix(-np.ones(N))
        G = matrix(np.vstack((-np.eye(N), np.eye(N))))
        h = matrix(np.hstack((np.zeros(N), np.ones(N) * C)))
        A = matrix(y.reshape(1, -1))
        b = matrix(0.0)

        solvers.options['show_progress'] = False
        solution = solvers.qp(P, q, G, h, A, b)
        alpha = np.ravel(solution['x'])

        # Support vectors
        sv_mask = alpha > 1e-5
        self.alpha = alpha
        self.support_vectors_ = X[sv_mask]
        self.support_labels = y[sv_mask]
        self.support_alpha = alpha[sv_mask]

        # Compute w, b
        if kernel == 'linear':
            self.w = np.sum((self.support_alpha * self.support_labels)[:, None] * self.support_vectors_, axis=0)
            idx = np.where((alpha > 1e-5) & (alpha < C))[0]
            if len(idx) > 0:
                self.b = np.mean(y[idx] - np.dot(X[idx], self.w))
            else:
                self.b = 0.0
        else:
            # Gaussian kernel: w not explicitly defined
            idx = np.where((alpha > 1e-5) & (alpha < C))[0]
            if len(idx) > 0:
                b_vals = []
                for i in idx:
                    sum_term = np.sum(alpha * y * K[i])
                    b_vals.append(y[i] - sum_term)
                self.b = np.mean(b_vals)
            else:
                self.b = 0.0
        self.train_time = time.time() - start

    def predict(self, X):
        '''
        Predict the class of the input data
        
        Args:
            X: np.array of shape (N, D) 
                where N is the number of samples and D is the flattened dimension of each image
                
        Returns:
            np.array of shape (N,)
                where N is the number of samples and y[i] is the class of the
                ith sample (0 or 1)
        '''
        
        if self.kernel_type == 'linear':
            preds = np.dot(X, self.w) + self.b
        else:
            K = self.gaussian_kernel(X, self.support_vectors_, self.gamma)
            preds = np.sum((self.support_alpha * self.support_labels) * K, axis=1) + self.b

        return (preds > 0).astype(int)
    
class SklearnSVM:
    def __init__(self):
        self.model = None
        self.kernel_type = None
        self.train_time = None

    def fit(self, X, y, kernel='linear', C=1.0, gamma=0.001):
        """
        Train SVM using scikit-learn's SVC.
        Args:
            X: np.array (N, D)
            y: np.array (N,)
            kernel: 'linear' or 'gaussian'
            C: float
            gamma: float (used only for gaussian)
        """
        self.kernel_type = kernel
        y = y.astype(int)

        if kernel == 'linear':
            used_kernel = 'linear'
        elif kernel == 'gaussian':
            used_kernel = 'rbf'
        else:
            raise ValueError("use 'linear' or 'gaussian' kernel")

        start = time.time()
        self.model = SVC(C=C, kernel=used_kernel, gamma=gamma if used_kernel == 'rbf' else 'scale')
        self.model.fit(X, y)
        self.train_time = time.time() - start

    def predict(self, X):
        """
        Predict class labels for input X.
        Returns: np.array of shape (N,)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        preds = self.model.predict(X)
        return preds
    
class MultiClassSVM:
    """
    Multiclass SVM using One-vs-One strategy (K-choose-2 binary classifiers)
    """

    def __init__(self):
        self.models = []
        self.class_pairs = []
        self.k = None # number of classes

    def fit(self, X, y, kernel='linear', C=1.0, gamma=0.001):
        """
        Trains one-vs-one SVMs for all class pairs.

        Args:
            X: np.array (N, D)
            y: np.array (N,)
            kernel: 'linear' or 'gaussian'
            C: regularization parameter
            gamma: kernel parameter (for gaussian)
        """
        self.k = len(np.unique(y))
        self.models = []
        self.class_pairs = []

        for (class_i, class_j) in combinations(range(self.k), 2):
            # extract samples of these two classes
            mask = np.logical_or(y == class_i, y == class_j)
            X_ij = X[mask]
            y_ij = y[mask]

            # relabel: class_i → 0, class_j → 1
            y_binary = np.where(y_ij == class_i, 0, 1)

            # train binary SVM
            svm = SupportVectorMachine()
            svm.fit(X_ij, y_binary, kernel=kernel, C=C, gamma=gamma)

            # store model and its class pair
            self.models.append(svm)
            self.class_pairs.append((class_i, class_j))

    def predict(self, X):
        """
        Predicts labels for test samples by majority voting across binary SVMs.
        """
        if not self.models:
            raise ValueError("Model not trained. Call fit() first.")

        votes = np.zeros((X.shape[0], self.k), dtype=int)

        for svm, (class_i, class_j) in zip(self.models, self.class_pairs):
            preds = svm.predict(X)
            for idx, pred in enumerate(preds):
                if pred == 0:
                    votes[idx, class_i] += 1
                else:
                    votes[idx, class_j] += 1

        final_preds = np.argmax(votes, axis=1)
        return final_preds


class MultiClassSVM_Sklearn:

    def __init__(self):
        self.model = None
        self.k = None

    def fit(self, X, y, kernel='linear', C=1.0, gamma=0.001):
        """
        Args:
            X: np.array (N, D)
            y: np.array (N,)
            kernel: 'linear' or 'rbf'  (rbf = gaussian)
            C: float, regularization parameter
            gamma: float, kernel parameter (ignored for linear)
        """
        if kernel == 'gaussian':
            kernel = 'rbf'

        self.model = SVC(kernel=kernel, C=C, gamma=gamma, decision_function_shape='ovo')
        self.model.fit(X, y)
        self.k = len(np.unique(y))

    def predict(self, X):
        """
        Predict the labels for input data.
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        return self.model.predict(X)

    def get_support_vectors(self):
        return self.model.support_vectors_
