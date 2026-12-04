# one shared L2 logistic scorer on embedding differences, no intercept
import logging

import numpy as np

log=logging.getLogger(__name__)


def _sigmoid(z):
    return 1.0/(1.0+np.exp(-np.clip(z,-60,60)))


def rms_scale(X):
    """training-set root-mean-square of each coordinate."""
    return np.sqrt(np.mean(X*X,axis=0))+1e-8


def fit_logistic(X,y,C,scale,max_iter=5000):
    """l2 logistic regression with no intercept."""
    from sklearn.linear_model import LogisticRegression
    if len(np.unique(y))<2:
        raise ValueError("training labels contain a single class")
    m=LogisticRegression(C=C,fit_intercept=False,solver="lbfgs",max_iter=max_iter); m.fit(X/scale,y)
    return m.coef_.ravel().astype(np.float64)


def predict_proba(X,w,scale):
    """probability that A is chosen."""
    return _sigmoid((X/scale)@w)


def log_loss(p,y):
    """mean log loss."""
    p=np.clip(p,1e-12,1-1e-12); return float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))


def select_C(X_fit,y_fit,X_val,y_val,grid,use_scale=True,metric="log_loss",max_iter=5000):
    """regularization strength with the lowest validation log loss."""
    scale=rms_scale(X_fit) if use_scale else np.ones(X_fit.shape[1]); rows=[]
    for C in grid:
        w=fit_logistic(X_fit,y_fit,C,scale,max_iter); p=predict_proba(X_val,w,scale)
        rows.append({"C":C,"val_log_loss":log_loss(p,y_val),"val_accuracy":float(np.mean((p>0.5)==(y_val==1))),
                     "n_fit":int(len(y_fit)),"n_val":int(len(y_val))})
        log.info("C=%g val_log_loss=%.4f val_acc=%.4f",C,rows[-1]["val_log_loss"],rows[-1]["val_accuracy"])
    if metric=="log_loss":
        best=min(rows,key=lambda r:(r["val_log_loss"],-r["val_accuracy"],r["C"]))
    else:
        best=max(rows,key=lambda r:(r["val_accuracy"],-r["val_log_loss"],-r["C"]))
    return best["C"],rows


def bootstrap_weights(X,y,users,C,scale,B,seed,max_iter=5000):
    """weights refit on user-bootstrap resamples."""
    rng=np.random.default_rng(seed); uniq=np.array(sorted(set(users)))
    rows_by_user={u:np.flatnonzero(users==u) for u in uniq}; W=[]
    for b in range(B):
        pick=rng.choice(uniq,size=len(uniq),replace=True); idx=np.concatenate([rows_by_user[u] for u in pick])
        try:
            W.append(fit_logistic(X[idx],y[idx],C,scale,max_iter))
        except ValueError:
            continue
        if (b+1)%25==0:
            log.info("bootstrap refit %d/%d",b+1,B)
    return np.stack(W)
