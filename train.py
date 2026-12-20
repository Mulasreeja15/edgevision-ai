"""Generate synthetic inspection tiles and fit a small browser classifier."""
import numpy as np,json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
r=np.random.default_rng(52)
y,x=np.indices((24,24))
def tile(k):
    a=r.normal(155,12)+r.normal(0,8,(24,24))+r.normal(0,4,(24,1))
    if k:
        u,v=r.uniform(7,17,2)
        t=r.uniform(0,np.pi)
        p=(x-u)*np.cos(t)+(y-v)*np.sin(t)
        q=(y-v)*np.cos(t)-(x-u)*np.sin(t)
        w=r.uniform(.5,1.1) if k==1 else r.uniform(2,4)
        a-=r.uniform(22,85)*np.exp(-.5*((p/w)**2+(q/(7 if k==1 else w))**2))
    return a.clip(0,255).astype(int)
def features(a):
    d=a.mean()-a
    m=np.maximum(0,d-20)**2
    z=m.sum()+1e-8
    X=x-(x*m).sum()/z; Y=y-(y*m).sum()/z
    xx=(X*X*m).sum()/z; yy=(Y*Y*m).sum()/z; xy=(X*Y*m).sum()/z
    return [d.max(),d.std(),np.mean(d>25)*100,100*np.hypot(xx-yy,2*xy)/(xx+yy+1e-6)]
def data(n):
    labels=np.repeat(np.arange(3),n)
    return np.array([features(tile(k)) for k in labels]),labels
a,b=data(800)
mu=a.mean(0);sd=a.std(0)
model=LogisticRegression(max_iter=500).fit((a-mu)/sd,b)
c,d=data(200)
matrix=confusion_matrix(d,model.predict((c-mu)/sd))
print(matrix,np.trace(matrix)/600)
demo=[]
for defects in [{19:1,25:2,57:1},{5:2,39:2,50:1,62:2},{}]:
    tiles=[tile(defects.get(i,0)) for i in range(80)]
    demo.append([t.flatten().tolist() for t in tiles])
# Adapted from BelAnas/vision-defect-detection. See EdgeVision-NOTICE.txt.
from types import SimpleNamespace
def at_threshold(record, confidence: float) -> dict:
    """Precision, recall and F1 for tile review when only predictions above `confidence` are kept."""
    keep = record.scores >= confidence
    tp = int(record.tp[keep, 0].sum())
    fp = int(keep.sum()) - tp
    fn = record.n_gt - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def best_f1_threshold(record, grid: np.ndarray | None = None) -> float:
    """The confidence that maximises F1. Called on validation data only."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2) if grid is None else grid
    f1 = [at_threshold(record, float(c))["f1"] for c in grid]
    return float(grid[int(np.argmax(f1))])



def review_record(features,labels):
    prob=model.predict_proba((features-mu)/sd)
    picks=prob.argmax(1)>0
    return SimpleNamespace(scores=prob.max(1)[picks],tp=(labels[picks]>0)[:,None],n_gt=int(sum(labels>0)))
valid=review_record(*data(150))
best=int(round(100*best_f1_threshold(valid,np.arange(30,96)/100)))
test=review_record(c,d)
stats={k:at_threshold(test,k/100) for k in range(30,101)}
assert all(v['tp']+v['fn']==400 for v in stats.values())
print(best,stats[best])

with open('model.js','w') as f:
    f.write('const model='+json.dumps(dict(best=best,stats=stats,w=(model.coef_/sd).tolist(),b=(model.intercept_-model.coef_@(mu/sd)).tolist(),demo=demo,cm=matrix.tolist()),separators=(',',':'))+';')
