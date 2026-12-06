from wordcloud import WordCloud
import matplotlib.pyplot as plt
import os
import numpy as np
import math

def confusion_matrix(y_true, y_pred, num_classes):
    cm=np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(y_true, y_pred):
        cm[true-1, pred-1] += 1  # assuming classes are 1-indexed
    return cm

def accuracy(y_true, y_pred):
    return np.mean(np.array(y_true) == np.array(y_pred))

def precision_recall_f1(y_true,y_pred,num_classes):
    cm = confusion_matrix(y_true, y_pred, num_classes)
    precisions, recalls, f1s = [], [], []

    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0
        f1 = (2 * precision * recall) / (precision + recall) if precision + recall > 0 else 0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    macro_precision = np.mean(precisions)
    macro_recall = np.mean(recalls)
    macro_f1 = np.mean(f1s)

    return macro_precision, macro_recall, macro_f1


def wordclouds_per_class(df, vocab, class_col="Class Index", text_col="Tokenized Description",
                         output_dir="wordclouds", pad_idx=0):
    """
    Generate word clouds for each class and display them in a single figure.
    Saves the figure in the given output directory.

    Args:
        df (pd.DataFrame): DataFrame containing tokenized text and class labels.
        vocab (dict): Mapping from token ids to words.
        class_col (str): Column name for class labels.
        text_col (str): Column name for tokenized text.
        output_dir (str): Directory to save the image.
        pad_idx (int): Index used for padding (ignored in word cloud).
    """
    os.makedirs(output_dir, exist_ok=True)
    classes = sorted(df[class_col].unique())
    num_classes = len(classes)

    # Determine grid size for subplots
    n_cols = min(4, num_classes)
    n_rows = math.ceil(num_classes / n_cols)

    plt.figure(figsize=(5 * n_cols, 5 * n_rows))

    for idx, c in enumerate(classes):
        # Extract and flatten tokens for this class
        texts_c = df.loc[df[class_col] == c, text_col].tolist()
        tokens_c = [token for tokens in texts_c for token in tokens if token != pad_idx]

        if len(tokens_c) == 0:
            continue

        # Convert token IDs back to words
        words_c = [vocab.get(t, "<UNK>") for t in tokens_c]
        text_c = " ".join(words_c)

        # Generate word cloud
        wordcloud = WordCloud(width=1000, height=600, background_color="white").generate(text_c)

        # Plot in the corresponding subplot
        plt.subplot(n_rows, n_cols, idx + 1)
        plt.imshow(wordcloud, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Class {c}", fontsize=14)

    plt.tight_layout()
    # Save the figure
    filename = os.path.join(output_dir, "wordcloud.png")
    plt.savefig(filename)
    print(f"Saved combined word cloud image → {filename}")
    plt.show()

