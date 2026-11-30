import itertools

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import FEATURES, TARGET, baseline_predict, load_splits

train, valid, test = load_splits()

def make(C, weight):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=weight, max_iter=1000))

def valid_auc(params):
    m = make(*params).fit(train[FEATURES], train[TARGET])
    return roc_auc_score(valid[TARGET], m.predict_proba(valid[FEATURES])[:, 1])

# 1. Tuning and threshold: validation season only
best = max(itertools.product([0.01, 0.1, 1, 10], [None, 'balanced']), key=valid_auc)
proba = make(*best).fit(train[FEATURES], train[TARGET]).predict_proba(valid[FEATURES])[:, 1]
thresholds = np.arange(0.1, 0.71, 0.05)
threshold = round(float(max(thresholds, key=lambda t: accuracy_score(valid[TARGET], proba >= t))), 2)
print('Best settings:', best, '| threshold:', threshold)

# 2. Refit on train + validation, then the final exam: the test set is used ONCE
full = pd.concat([train, valid])
model = make(*best).fit(full[FEATURES], full[TARGET])
proba = model.predict_proba(test[FEATURES])[:, 1]
pred = (proba >= threshold).astype(int)
print('Baseline accuracy:', round((baseline_predict(test) == test[TARGET]).mean(), 3))
print('Accuracy: ', round(accuracy_score(test[TARGET], pred), 3))
print('Precision:', round(precision_score(test[TARGET], pred, zero_division=0), 3))
print('Recall:   ', round(recall_score(test[TARGET], pred, zero_division=0), 3))
print('ROC-AUC:  ', round(roc_auc_score(test[TARGET], proba), 3))

joblib.dump({'model': model, 'features': FEATURES, 'threshold': threshold}, 'model.joblib')
print('Saved model.joblib')