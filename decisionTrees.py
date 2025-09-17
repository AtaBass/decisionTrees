import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from networkx.drawing.nx_pydot import graphviz_layout
from matplotlib.widgets import Slider, Button
plt.style.use('./deeplearning.mplstyle')



############################

def get_best_split(X, y, node_indices):   
    num_features = X.shape[1]
    
    best_feature = -1

    max_info_gain = 0
    for feature in range(num_features):
        info_gain = compute_information_gain(X, y, node_indices, feature)
        if info_gain > max_info_gain:
            max_info_gain = info_gain
            best_feature = feature
        
   
    return best_feature


def indices_to_text(indices):
    
    return " ".join(str(int(i)) for i in indices)

def build_tree_recursive_text(X, y, node_indices, branch_name, max_depth, current_depth):
    #obligation to have leaf
    if current_depth == max_depth or len(node_indices) == 0:
        indent = " " * (2 * current_depth)
        print(f"{indent}{branch_name.lower()} leaf indices {indices_to_text(node_indices)}")
        return

    
    best_feature = get_best_split(X, y, node_indices)

    #decision node
    indent = " " * (2 * current_depth)
    print(f"{indent}depth {current_depth} {branch_name.lower()} split feature {best_feature}")

    #recursive method
    left_indices, right_indices = split_dataset(X, node_indices, best_feature)

    build_tree_recursive_text(X, y, left_indices,  "Left",  max_depth, current_depth + 1)
    build_tree_recursive_text(X, y, right_indices, "Right", max_depth, current_depth + 1)


def compute_entropy(y):

    entropy = 0
    
    if len(y) == 0:
        return 0
    entropy = sum(y[y==1])/len(y)
    if entropy == 0 or entropy == 1:
        return 0
    else:
        return -entropy*np.log2(entropy) - (1-entropy)*np.log2(1-entropy)
     

def split_dataset(X, node_indices, feature):

    left_indices = []
    right_indices = []

    for i in node_indices:
        if X[i][feature] == 1:
            left_indices.append(i)
        else:
            right_indices.append(i)
        
    return left_indices, right_indices   
    

def compute_information_gain(X, y, node_indices, feature):
    
    left_indices, right_indices = split_dataset(X, node_indices, feature)
    
    X_node, y_node = X[node_indices], y[node_indices]
    X_left, y_left = X[left_indices], y[left_indices]
    X_right, y_right = X[right_indices], y[right_indices]
    
    information_gain = 0
    
    node_entropy = compute_entropy(y_node)
    left_entropy = compute_entropy(y_left)
    right_entropy = compute_entropy(y_right)
    w_left = len(X_left) / len(X_node)
    w_right = len(X_right) / len(X_node)
    weighted_entropy = w_left * left_entropy + w_right * right_entropy
    information_gain = node_entropy - weighted_entropy
    
    return information_gain

def print_tree(X, y, max_depth):
    all_indices = list(range(len(X)))
    print("root start")
    build_tree_recursive_text(X, y, all_indices, "Root", max_depth, 0)
    print("root end")


############################
X_train = np.array([[1, 1, 1],
[0, 0, 1],
 [0, 1, 0],
 [1, 0, 1],
 [1, 1, 1],
 [1, 1, 0],
 [0, 0, 0],
 [1, 1, 0],
 [0, 1, 0],
 [0, 1, 0]])

y_train = np.array([1, 1, 0, 0, 1, 1, 0, 1, 0, 0])


def entropy(p):
    if p == 0 or p == 1:
        return 0
    else:
        return -p * np.log2(p) - (1- p)*np.log2(1 - p)
    
print(entropy(0.5))

#split the node for each features
def split_indices(X, index_feature):
   
    left_indices = []
    right_indices = []
    for i,x in enumerate(X):
        if x[index_feature] == 1:
            left_indices.append(i)
        else:
            right_indices.append(i)
    return left_indices, right_indices

split_indices(X_train, 0)


#return the weighted entropy from splited dataset
def weighted_entropy(X,y,left_indices,right_indices):
    
    w_left = len(left_indices)/len(X)
    w_right = len(right_indices)/len(X)
    p_left = sum(y[left_indices])/len(left_indices)
    p_right = sum(y[right_indices])/len(right_indices)
    
    weighted_entropy = w_left * entropy(p_left) + w_right * entropy(p_right)
    return weighted_entropy

#informatin gain to choose which feature to split
def information_gain(X, y, left_indices, right_indices):
    
    p_node = sum(y)/len(y)
    h_node = entropy(p_node)
    w_entropy = weighted_entropy(X,y,left_indices,right_indices)
    return h_node - w_entropy

for i, feature_name in enumerate(['Ear Shape', 'Face Shape', 'Whiskers']):
    left_indices, right_indices = split_indices(X_train, i)
    i_gain = information_gain(X_train, y_train, left_indices, right_indices)
    print(f"Feature: {feature_name}, information gain if we split the root node using this feature: {i_gain:.2f}")
    
tree = []
print_tree(X_train, y_train, max_depth=1)

tree = []
print_tree(X_train, y_train, max_depth=2)