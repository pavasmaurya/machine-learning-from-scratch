import numpy as np

class NaiveBayes:
    def __init__(self, num_classes, vocab_size, pad_idx=0, alpha=1.0):
        """
        Multinomial Naive Bayes with single theta per class (no positional multinoulli)
        
        Args:
            num_classes (int): Number of classes
            vocab_size (int): Vocabulary size
            pad_idx (int): Index of padding token
            alpha (float): Laplace smoothing parameter
        """
        self.num_classes = num_classes
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.alpha = alpha

    def fit(self, df, class_col="Class Index", text_col="Tokenized Description"):
        """
        Learn class priors and word probabilities per class.
        """
        X = np.array(df[text_col].tolist())   # shape (N,L)
        y = np.array(df[class_col].tolist())  # shape (N,)
        N, L = X.shape
        C = self.num_classes
        V = self.vocab_size
        pad = self.pad_idx
        alpha = self.alpha

        # Compute class priors
        class_counts = np.bincount(y, minlength=C+1)[1:]  # shape (C,)
        self.phi = class_counts / N                       # shape (C,)

        # Compute class-word probabilities
        self.theta = np.zeros((C, V), dtype=np.float64)   # shape (C,V)
        for c in range(1, C+1):
            X_c = X[y == c]                                # all rows with class c
            tokens = X_c[X_c != pad]                       # flatten and ignore padding
            if len(tokens) == 0:
                self.theta[c-1, :] = 1.0 / V
                continue
            token_counts = np.bincount(tokens, minlength=V)
            self.theta[c-1, :] = (token_counts + alpha) / (np.sum(token_counts) + alpha * V)

        return self

    def predict(self, df, text_col="Tokenized Description", predicted_col="Predicted"):
        """
        Predict class labels for the input DataFrame.
        """
        X = np.array(df[text_col].tolist())
        N, L = X.shape
        C = self.num_classes
        pad = self.pad_idx

        log_phi = np.log(self.phi + 1e-9)     # shape (C,)
        log_theta = np.log(self.theta + 1e-9) # shape (C,V)

        preds = np.zeros(N, dtype=np.int32)
        for i in range(N):
            tokens = X[i]
            valid_tokens = tokens[tokens != pad]
            log_probs = np.copy(log_phi)
            if len(valid_tokens) > 0:
                # vectorized addition of log probabilities for each token
                log_probs += log_theta[:, valid_tokens].sum(axis=1)
            preds[i] = np.argmax(log_probs) + 1  # 1-indexed classes

        df[predicted_col] = preds
        return df
    
    def predict_combined(model_title, model_content, df, title_col="Tokenized Title", content_col="Tokenized Content",
                     predicted_col="Predicted", lambda_title=0.5):
        """
        Combine two naive bayes models (title & content) by summing log-likelihoods.
        lambda_title in [0,1] weights title score.
        """

        X_t = np.array(df[title_col].tolist())    # (N, L_t)
        X_c = np.array(df[content_col].tolist())  # (N, L_c)

        N = X_t.shape[0]
        C = model_title.num_classes

        log_phi = np.log(model_title.phi + 1e-12)  # (C,)

        log_theta_t = np.log(model_title.theta + 1e-12)    # (C, V_t)
        log_theta_c = np.log(model_content.theta + 1e-12)  # (C, V_c)

        pad_t = model_title.pad_idx
        pad_c = model_content.pad_idx

        preds = np.zeros(N, dtype=int)

        for i in range(N):
            # title part
            tokens_t = X_t[i]
            tokens_t = tokens_t[tokens_t != pad_t]
            title_scores = np.copy(log_phi)
            if tokens_t.size > 0:
                title_scores += log_theta_t[:, tokens_t].sum(axis=1)

            # content part
            tokens_c = X_c[i]
            tokens_c = tokens_c[tokens_c != pad_c]
            content_scores = np.copy(log_phi)
            if tokens_c.size > 0:
                content_scores += log_theta_c[:, tokens_c].sum(axis=1)

            # combine (use weighting)
            combined_scores = log_phi+(lambda_title * (title_scores-log_phi)) + ((1.0 - lambda_title) * (content_scores-log_phi))

            preds[i] = np.argmax(combined_scores) + 1  # 1-indexed

        df[predicted_col] = preds
        return df
