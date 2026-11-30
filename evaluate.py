import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import FEATURES, TARGET, load_splits

train, valid, test = load_splits()       # test is NOT touched here

# 1. Precision, recall, and the confusion matrix on the validation season
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(train[FEATURES], train[TARGET])
pred = model.predict(valid[FEATURES])
print('Precision:', round(precision_score(valid[TARGET], pred, zero_division=0), 3))
print('Recall:   ', round(recall_score(valid[TARGET], pred, zero_division=0), 3))
ConfusionMatrixDisplay.from_predictions(valid[TARGET], pred)
plt.show()

# 2. When does a tree start to memorise? Compare train and validation accuracy.
for depth in range(1, 9):
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(train[FEATURES], train[TARGET])
    print(depth, round(tree.score(train[FEATURES], train[TARGET]), 3),
          round(tree.score(valid[FEATURES], valid[TARGET]), 3))