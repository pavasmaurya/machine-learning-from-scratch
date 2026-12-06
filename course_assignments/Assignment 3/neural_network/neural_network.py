import numpy as np
import pandas as pd
import os
import cv2

def load_images_from_folder(root_dir,start_label,end_label,img_shape=(32,32)):
    X,y=[],[]
    for label in range(start_label,end_label+1):
        folder_name = f"{label:02d}"  # formats 1→'01'
        folder_path = os.path.join(root_dir, folder_name)

        if not os.path.exists(folder_path):
            print(f"Warning: Folder {folder_name} not found, skipping.")
            continue

        for file_name in os.listdir(folder_path):
            if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                img_path = os.path.join(folder_path, file_name)
                img = cv2.imread(img_path)# Read image (BGR)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Convert to RGB
                img = cv2.resize(img, img_shape)# Resize to fixed shape
                X.append(img)
                y.append(label - start_label)# Labels from 0 to (end_label - start_label)

    X = np.array(X, dtype=np.float32)/255.0 # normalize to [0,1],shape (num_samples,32,32,3)
    X = X.reshape(X.shape[0], -1)  # Flatten images to shape (num_samples, 3*32*32)
    y = np.array(y, dtype=np.int64)
    print(f"Loaded {len(X)} images from {root_dir}")
    return X, y
def confusion_matrix(y_true, y_pred, num_classes):
    cm=np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(y_true, y_pred):
        cm[true, pred] += 1  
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



def softmax_loss(x, y):
    shifted_logits = x - np.max(x, axis=1, keepdims=True)
    Z = np.sum(np.exp(shifted_logits), axis=1, keepdims=True)
    log_probs = shifted_logits - np.log(Z)
    probs = np.exp(log_probs)
    N = x.shape[0]
    loss = -np.sum(log_probs[np.arange(N), y]) / N
    dx = probs.copy()
    dx[np.arange(N), y] -= 1
    dx /= N
    return loss, dx

class Linear:
    def __init__(self):
        pass
    @staticmethod
    def forward(x,w,b):
        #x shape: (batch_size, in_features)
        #w shape: (in_features, out_features)
        #b shape: (out_features,)
        out= x @ w + b
        cache = (x, w, b)
        return out,cache
    @staticmethod
    def backward(dout,cache):
        x,w,b=cache
        dx = dout @ w.T
        dw = x.T @ dout
        db = np.sum(dout, axis=0)
        return dx,dw,db
    
class ReLU:
    def __init__(self):
        pass
    @staticmethod
    def forward(x):
        out = np.maximum(0,x)
        cache = x
        return out,cache
    @staticmethod
    def backward(dout,cache):
        x=cache
        dx = dout * (x > 0)
        return dx
    
class sigmoid:
    def __init__(self):
        pass
    @staticmethod
    def forward(x):
        out = 1 / (1 + np.exp(-x))
        cache = out
        return out,cache
    @staticmethod
    def backward(dout,cache):
        sig=cache
        dx = dout * sig * (1 - sig)
        return dx
    

class Linear_ReLU:
    def __init__(self):
        pass
    @staticmethod
    def forward(x,w,b):
        a,fc_cache=Linear.forward(x,w,b)
        out,relu_cache=ReLU.forward(a)
        cache = (fc_cache,relu_cache)
        return out,cache
    @staticmethod
    def backward(dout,cache):
        fc_cache,relu_cache=cache
        da=ReLU.backward(dout,relu_cache)
        dx,dw,db=Linear.backward(da,fc_cache)
        return dx,dw,db
    

class Linear_Sigmoid:
    def __init__(self):
        pass
    @staticmethod
    def forward(x,w,b):
        a,fc_cache=Linear.forward(x,w,b)
        out,sig_cache=sigmoid.forward(a)
        cache = (fc_cache,sig_cache)
        return out,cache
    @staticmethod
    def backward(dout,cache):
        fc_cache,sig_cache=cache
        da=sigmoid.backward(dout,sig_cache)
        dx,dw,db=Linear.backward(da,fc_cache)
        return dx,dw,db



class NeuralNetwork:
    def __init__(self,hidden_dims,input_dim=3*32*32,num_classes=36,activation='sigmoid',update_rule='sgd'):
        if activation not in ['sigmoid','relu']:
            raise ValueError("Activation must be either 'sigmoid' or 'relu'")
        if len(hidden_dims)<1:
            raise ValueError("There must be at least one hidden layer")
        self.hidden_dims = hidden_dims
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.activation = activation
        self.update_rule = update_rule

        if self.activation == 'relu':
            self.layer_module = Linear_ReLU
        else:
            self.layer_module = Linear_Sigmoid
        self.params = {}
        self.num_layers = 1 + len(hidden_dims)

        self.layer_dims = [self.input_dim] + self.hidden_dims + [self.num_classes]
        for i in range(1, len(self.layer_dims)):
            fan_in = self.layer_dims[i-1]
            self.params[f'W{i}'] = np.random.randn(fan_in, self.layer_dims[i]) * np.sqrt(2.0 / fan_in)
            self.params[f'b{i}'] = np.zeros(self.layer_dims[i])

        
    def loss(self,X,y=None):
        mode='train' if y is not None else 'test'
        scores = None
        cache_list = []
        z_list = []
        z1,cache_1 = self.layer_module.forward(X,self.params['W1'],self.params['b1'])
        z_list.append(z1)
        cache_list.append(cache_1)
        for i in range(1,self.num_layers-1):
            zi,cache_i = self.layer_module.forward(z_list[i-1],self.params['W'+str(i+1)],self.params['b'+str(i+1)])
            z_list.append(zi)
            cache_list.append(cache_i)

        scores,cache_last = Linear.forward(z_list[-1],self.params['W'+str(self.num_layers)],self.params['b'+str(self.num_layers)])
        z_list.append(scores)
        cache_list.append(cache_last)
        if mode=='test':
            return scores
        loss,grads=0.0,{}
        # Softmax loss
        loss, dscores =softmax_loss(scores, y)
        dz, dw, db = Linear.backward(dscores, cache_list[-1])
        grads['W' + str(self.num_layers)] = dw
        grads['b' + str(self.num_layers)] = db
        for i in range(self.num_layers-2, -1, -1):
            dz, dw, db = self.layer_module.backward(dz, cache_list[i])
            grads['W' + str(i + 1)] = dw
            grads['b' + str(i + 1)] = db
            
        return loss, grads

    def train_step(self,X,y,learning_rate=1e-2):
        loss, grads = self.loss(X, y)
        for i in range(1, self.num_layers + 1):
            self.params['W' + str(i)] = sgd_update(self.params['W' + str(i)], grads['W' + str(i)], learning_rate)
            self.params['b' + str(i)] = sgd_update(self.params['b' + str(i)], grads['b' + str(i)], learning_rate)
        return loss
    
    def train(self, X, y, num_epochs=200, learning_rate=1e-2, batch_size=64,
            verbose=False, min_delta=5e-3, patience=10,min_epochs_fraction=0.25):

        best_loss = float('inf')
        epochs_no_improve = 0
        num_samples = X.shape[0]

        indices = np.arange(num_samples)

        for epoch in range(num_epochs):
            np.random.shuffle(indices)

            epoch_loss = 0.0
            num_batches = int(np.ceil(num_samples / batch_size))

            # Iterate over mini-batches via shuffled indices
            for i in range(num_batches):
                start = i * batch_size
                end = min((i + 1) * batch_size, num_samples)
                batch_idx = indices[start:end]        # pick batch indices
                X_batch = X[batch_idx]             
                y_batch = y[batch_idx]

                batch_loss = self.train_step(X_batch, y_batch, learning_rate)
                epoch_loss += batch_loss

            # Average loss for this epoch
            epoch_loss /= num_batches

            if verbose and epoch % 10 == 0:
                print(f"Epoch {epoch}/{num_epochs}, Loss: {epoch_loss:.4f}")

            # Early stopping logic
            if best_loss - epoch_loss > min_delta:
                best_loss = epoch_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience and epoch >= num_epochs * min_epochs_fraction:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break


    def predict(self,X):
        scores = self.loss(X)
        y_pred = np.argmax(scores, axis=1)
        return y_pred
    
    def save_weights(self, filepath):
        np.savez(filepath, **self.params)

    def load_weights(self, filepath, exclude_last_layer=False):
        loaded = np.load(filepath)
        for key in self.params:
            if exclude_last_layer and key in [f"W{self.num_layers}", f"b{self.num_layers}"]:
                continue
            self.params[key] = loaded[key]


def sgd_update(w,dw,learning_rate):
    w -= learning_rate * dw
    return w


        