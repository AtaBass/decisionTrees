

from collections import Counter, defaultdict
import math

#categories and features
FEATURES = {
    "ear_shape": ["Pointy","Floppy"],
    "face_shape": ["Round","Not round"],
    "whiskers": ["Present","Absent"],
}
#dataset
data = [
    {"ear_shape":"Pointy","face_shape":"Round","whiskers":"Present","y":1},
    {"ear_shape":"Floppy","face_shape":"Not round","whiskers":"Present","y":1},
    {"ear_shape":"Floppy","face_shape":"Round","whiskers":"Absent","y":0},
    {"ear_shape":"Pointy","face_shape":"Not round","whiskers":"Present","y":0},
    {"ear_shape":"Pointy","face_shape":"Round","whiskers":"Present","y":1},
    {"ear_shape":"Pointy","face_shape":"Round","whiskers":"Absent","y":1},
    {"ear_shape":"Floppy","face_shape":"Not round","whiskers":"Absent","y":0},
    {"ear_shape":"Pointy","face_shape":"Round","whiskers":"Absent","y":1},
    {"ear_shape":"Floppy","face_shape":"Round","whiskers":"Absent","y":0},
    {"ear_shape":"Floppy","face_shape":"Round","whiskers":"Absent","y":0},
]

FEATURE_ORDER = ["whiskers","ear_shape","face_shape"]

#entropy and information gain 
def class_counts(rows): return Counter(r["y"] for r in rows) #num of examples
def entropy(rows):
    total=len(rows)
    
    if total==0: return 0.0
    H=0.0
    for n in class_counts(rows).values():
        p=n/total
        H -= p*math.log2(p)
    return H

def split_by_feature(rows,feat):
    buckets=defaultdict(list)
    
    for r in rows: buckets[r[feat]].append(r)
    return buckets

def weighted_entropy(rows,feat):#for subsets
    total=len(rows)
    return sum((len(s)/total)*entropy(s) for s in split_by_feature(rows,feat).values())

def information_gain(rows,feat):
    return entropy(rows)-weighted_entropy(rows,feat)

def majority_label(rows):#deciding the crowded class
    c=class_counts(rows)
    
    if not c: return 1
    m=max(c.values()); majors=[k for k,v in c.items() if v==m]
    return 1 if 1 in majors else majors[0]

#selects the highest ig
def best_split(rows,feats):
    best,best_ig=None,-1
    
    for f in feats:
        ig=information_gain(rows,f)
        if ig>best_ig: best,best_ig=f,ig
    return best,best_ig


def build_tree(rows,feats=None,depth=0):
    #arrange the features
    if feats is None: feats=list(FEATURE_ORDER)
    #when a node is %100 one class
    counts=class_counts(rows)
    if len(counts)<=1:
        return {"type":"leaf","label": next(iter(counts)) if counts else 1, "count": sum(counts.values())}
    #crowded class
    if not feats: return {"type":"leaf","label": majority_label(rows), "count": sum(counts.values())}
    
    f,ig=best_split(rows,feats)
    if f is None or ig<=1e-12:
        return {"type":"leaf","label": majority_label(rows), "count": sum(counts.values())}
    #recursion
    children={}; rem=[x for x in feats if x!=f]
    for v in FEATURES[f]:
        subset=split_by_feature(rows,f).get(v,[])
        children[v]=build_tree(subset,rem,depth+1) if subset else {"type":"leaf","label":majority_label(rows),"count":0}
    return {"type":"node","feature":f,"children":children,"default":majority_label(rows)}

#prediction
def predict_one(tree,x):
    while tree["type"]!="leaf":
        f=tree["feature"]; v=x.get(f)
        tree=tree["children"].get(v,{"type":"leaf","label":tree["default"],"count":0})
    return tree["label"]
def predict(tree,X): return [predict_one(tree,x) for x in X]


def print_tree(node,prefix=""):
    lbl=lambda y: "Kedi(1)" if y==1 else "Köpek(0)"
    if node["type"]=="leaf":
        print(prefix+f"→ {lbl(node['label'])} [n={node['count']}]")
        return
    f=node["feature"]; print(prefix+f"[{f}]")
    vals=list(node["children"].keys())
    for i,v in enumerate(vals):
        branch="└── " if i==len(vals)-1 else "├── "
        nxt=prefix+("    " if i==len(vals)-1 else "│   ")
        print(prefix+branch+v)
        print_tree(node["children"][v],nxt)


tree=build_tree(data)
print("=== Karar Ağacı ===")
print_tree(tree)

#testset
tests=[
    {"ear_shape":"Pointy","face_shape":"Round","whiskers":"Present","y":1},
    {"ear_shape":"Floppy","face_shape":"Round","whiskers":"Absent","y":0},
    {"ear_shape":"Pointy","face_shape":"Round","whiskers":"Absent","y":1},
    {"ear_shape":"Floppy","face_shape":"Not round","whiskers":"Present","y":1},
]
preds=predict(tree,tests)

print("\n=== Test Tahminleri ===")
for x,yhat in zip(tests,preds):
    ytrue=x["y"]
    print(f"Ear:{x['ear_shape']:<7} Face:{x['face_shape']:<9} Whiskers:{x['whiskers']:<7} | Gerçek: {'Kedi' if ytrue==1 else 'Köpek'}({ytrue}) --> Tahmin: {'Kedi' if yhat==1 else 'Köpek'}({yhat})")
