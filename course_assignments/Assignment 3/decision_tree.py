import numpy as np
import pandas as pd
import copy 

def one_hot_encode(X_train: pd.DataFrame,
                   X_val: pd.DataFrame = None,
                   X_test: pd.DataFrame = None):
    X_train_enc = X_train.copy()
    cat_cols = [col for col in X_train_enc.columns if X_train_enc[col].dtype == 'object']

    for col in cat_cols:
        dummies = pd.get_dummies(X_train_enc[col], prefix=col, dtype=int)
        X_train_enc = pd.concat([X_train_enc.drop(columns=[col]), dummies], axis=1)

    def encode_other(df):
        if df is None:
            return None
        df_enc = df.copy()
        for col in cat_cols:
            dummies = pd.get_dummies(df_enc[col], prefix=col, dtype=int)
            df_enc = pd.concat([df_enc.drop(columns=[col]), dummies], axis=1)
        df_enc = df_enc.reindex(columns=X_train_enc.columns, fill_value=0)
        return df_enc

    X_val_enc = encode_other(X_val)
    X_test_enc = encode_other(X_test)

    return X_train_enc, X_val_enc, X_test_enc


class DecisionTree:
    def __init__(self,max_depth=None,criterion='entropy',use_pruning=False):
        self.max_depth = max_depth
        self.criterion = criterion
        if self.criterion=='entropy':
            self.criterion_function = self.entropy
        elif self.criterion=='gini':
            self.criterion_function = self.gini_impurity
        else:
            raise ValueError("Criterion must be either 'entropy' or 'gini'")
        self.use_pruning = use_pruning
        self.tree = None


    def entropy(self,y):
        value,counts=np.unique(y,return_counts=True)
        prob=counts/counts.sum()
        return -np.sum(prob*np.log2(prob+1e-9))
    
    def gini_impurity(self,y):
        value,counts=np.unique(y,return_counts=True)
        prob=counts/counts.sum()
        return 1 - np.sum(prob**2)
    

    def infer_feature_type(self,series,threshold=10):
        if series.dtype=='object':
            return 'categorical'
        if series.nunique()<=threshold:
            return 'categorical'
        return 'numerical'
    
    def information_gain(self,y,x_col,feature_type):
        parent_criterion=self.criterion_function(y)
        n=len(y)

        if feature_type=='numerical':
            median=x_col.median()
            left=x_col<=median
            right= ~left
            H_left=self.criterion_function(y[left]) if left.any()>0 else 0
            H_right=self.criterion_function(y[right]) if right.any()>0 else 0
            child_criterion=(left.sum()/n)*H_left + (right.sum()/n)*H_right

        else:
            child_criterion=0
            for value in x_col.unique():
                subset = (x_col == value)
                H_subset = self.criterion_function(y[subset]) if subset.any() > 0 else 0
                child_criterion += (subset.sum()/n) * H_subset
        return parent_criterion - child_criterion
    
    def best_split(self,X,y):
        best_feature, best_ig = None, -1
        for feature in X.columns:
            feature_type = self.infer_feature_type(X[feature])
            ig = self.information_gain(y, X[feature],feature_type)
            if ig > best_ig:
                best_ig = ig
                best_feature = feature
        return best_feature, best_ig
    
    def majority_class(self,y):
        return pd.Series(y).value_counts().idxmax()
    

    def build_tree(self,X,y,depth=0):
        #recursively build the decision tree
        #stopping criteria
        if len(np.unique(y))==1 or (self.max_depth is not None and depth>=self.max_depth) or len(y)==0:
            return {'leaf':True,'majority':self.majority_class(y)}
        
        feature,ig=self.best_split(X,y)
        if ig <= 0:
            return {'leaf': True, 'majority': self.majority_class(y)}
        
        feature_type=self.infer_feature_type(X[feature])

        node = {'leaf': False, 'feature': feature, 'children': {}, 'majority': self.majority_class(y), 'type': feature_type}

        if feature_type=='categorical':
            for val in np.unique(X[feature]):
                idx = X[feature] == val
                child = self.build_tree(X[idx].drop(columns=[feature]), y[idx], depth + 1)
                node['children'][val] = child
        else:
            median_val = X[feature].median()
            left_idx = X[feature] <= median_val
            right_idx = X[feature] > median_val

            left_child = self.build_tree(X[left_idx], y[left_idx], depth + 1)
            right_child = self.build_tree(X[right_idx], y[right_idx], depth + 1)

            node['children'] = {
                f"<= {median_val:.5f}": left_child,
                f"> {median_val:.5f}": right_child
            }
            node['split_val'] = median_val
        return node
    
    def fit(self,X,y):
        self.tree = self.build_tree(X,y)

    def non_leaf_nodes_paths(self,node,path=None):
        if path is None:
            path=[]
        targets=[]
        if not node['leaf']:
            if path:
                targets.append(path)
            for value,child in node['children'].items():
                targets.extend(self.non_leaf_nodes_paths(child,path+[value]))
        return targets
    
    def prune_in_place(self, node, path):
        sub = node
        for key in path[:-1]:
            sub = sub['children'][key]
        key = path[-1]
        backup = sub['children'][key]
        sub['children'][key] = {'leaf': True, 'majority': backup['majority']}
        return backup  # return subtree for restoring later


    def restore_prune(self, node, path, backup):
        sub = node
        for key in path[:-1]:
            sub = sub['children'][key]
        sub['children'][path[-1]] = backup

    
    def accuracy(self,X,y,tree=None):
        if tree is not None:
            # Temporarily swap tree
            original_tree = self.tree
            self.tree = tree
            preds = self.predict(X)
            self.tree = original_tree
        else:
            preds = self.predict(X)
        return np.mean(preds == np.array(y))
    
    def count_nodes(self,node):
            if node['leaf']:
                return 1
            return 1 + sum(self.count_nodes(child) for child in node['children'].values())
    
    def post_pruning(self, X_train, y_train, X_val, y_val, X_test, y_test, verbose=False):
        if self.tree is None:
            raise ValueError("Tree not trained yet. Call fit() before pruning.")

        num_nodes = [self.count_nodes(self.tree)]
        train_accs = [self.accuracy(X_train, y_train)]
        val_accs = [self.accuracy(X_val, y_val)]
        test_accs = [self.accuracy(X_test, y_test)]

        best_val_acc = val_accs[-1]
        improved = True

        if verbose:
            print(f"Initial: Nodes={num_nodes[-1]}, Val Acc={best_val_acc:.4f}")

        # Iteratively prune
        while improved:
            improved = False
            best_path = None
            best_gain = 0

            # Gather all non-leaf node paths
            paths = self.non_leaf_nodes_paths(self.tree)

            # Try pruning each node *in place*, restoring afterward
            for path in paths:
                backup = self.prune_in_place(self.tree, path)
                val_acc = self.accuracy(X_val, y_val)
                self.restore_prune(self.tree, path, backup)

                gain = val_acc - best_val_acc
                if gain > best_gain:
                    best_gain = gain
                    best_path = path

            # Apply best pruning if it helped
            if best_path is not None:
                self.prune_in_place(self.tree, best_path)
                best_val_acc += best_gain
                improved = True

                n_nodes = self.count_nodes(self.tree)
                num_nodes.append(n_nodes)
                train_accs.append(self.accuracy(X_train, y_train))
                val_accs.append(best_val_acc)
                test_accs.append(self.accuracy(X_test, y_test))

                if verbose:
                    print(f"→ Pruned node | Nodes={n_nodes} | Val Acc={best_val_acc:.4f}")

        if verbose:
            print(f"Final pruned tree: {num_nodes[-1]} nodes | Best Val Acc={best_val_acc:.4f}")

        return train_accs, val_accs, test_accs, num_nodes
                    

    def predict_one(self, row,cols, node=None):
        if node is None:
            node = self.tree

        if node['leaf']:
            return node['majority']

        feature = node['feature']
        try:
            val = row[cols.index(feature)]
        except ValueError:
            # feature missing in row — treat current node as leaf
            return node['majority']

        # normal path
        if node['type']=='categorical':
            if val in node['children']:
                return self.predict_one(row,cols, node['children'][val])
            else:
                # unseen category — treat current node as leaf
                return node['majority']
        else:
            median_val = node['split_val']
            if val <= median_val:
                return self.predict_one(row,cols, node['children'][f"<= {median_val:.5f}"])
            else:
                return self.predict_one(row,cols, node['children'][f"> {median_val:.5f}"])


    def predict(self, X):
        X_np=X.to_numpy()
        cols=list(X.columns)
        preds=np.zeros(len(X_np),dtype=int)
        for i,row in enumerate(X_np):
            preds[i]=self.predict_one(row,cols,self.tree)
        return preds



        

