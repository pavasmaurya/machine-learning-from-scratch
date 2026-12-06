import os
import numpy as np
from PIL import Image



def load_images_from_folder(root_dir):
    X, y = [], []
    class_names = sorted(os.listdir(root_dir))
    for label, class_name in enumerate(class_names):
        class_path = os.path.join(root_dir, class_name)
        if not os.path.isdir(class_path):
            continue
        for file in os.listdir(class_path):
            if file.lower().endswith('.jpg'):
                img_path = os.path.join(class_path, file)
                img = Image.open(img_path).convert('RGB').resize((32, 32))
                arr = np.asarray(img, dtype=np.float32) / 255.0
                X.append(arr.flatten()) #shape (32*32*3,)
                y.append(label) 
    X = np.array(X)
    y = np.array(y)
    return X, y, class_names


def load_images_from_binary_folders(folder0, folder1, label0=0, label1=1, image_size=(32, 32)):
    """
    Loads all images from two folders and assigns manual labels 0 and 1.

    Args:
        folder0: path to first class folder (label0)
        folder1: path to second class folder (label1)
        label0, label1: int labels (0 or 1)
        image_size: resize target, default (32, 32)
    
    Returns:
        X: np.array (N, 3072)
        y: np.array (N,)
    """
    def load_folder(folder, label):
        X, y = [], []
        for file in os.listdir(folder):
            if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                path = os.path.join(folder, file)
                img = Image.open(path).convert('RGB').resize(image_size)
                arr = np.asarray(img, dtype=np.float32) / 255.0
                X.append(arr.flatten())
                y.append(label)
        return X, y

    X0, y0 = load_folder(folder0, label0)
    X1, y1 = load_folder(folder1, label1)

    X = np.array(X0 + X1)
    y = np.array(y0 + y1)

    # shuffle to mix both classes
    idx = np.arange(len(y))
    np.random.shuffle(idx)
    X, y = X[idx], y[idx]

    return X, y
