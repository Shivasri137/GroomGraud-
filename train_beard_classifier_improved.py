# train_beard_classifier_improved.py
import os
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.calibration import CalibratedClassifierCV

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# Load embeddings and labels created by collect_embeddings.py
X = np.load(os.path.join(MODELS_DIR, "embeddings.npy"))
y = np.load(os.path.join(MODELS_DIR, "labels.npy"))

print("Data shape:", X.shape, "Labels:", y.shape)
# train/val split (stratify to keep class balance)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# base logistic with balanced class weight
base = LogisticRegression(max_iter=4000, class_weight="balanced", solver="lbfgs")
# calibrate probabilities so outputs are better behaved
clf = CalibratedClassifierCV(base, cv=3)
print("Training classifier (may take a few seconds)...")
clf.fit(X_train, y_train)

# evaluate
pred = clf.predict(X_val)
probs = clf.predict_proba(X_val)[:, 1]
print("Val acc:", accuracy_score(y_val, pred))
print(classification_report(y_val, pred))

# save model
OUT = os.path.join(MODELS_DIR, "beard_clf.joblib")
joblib.dump(clf, OUT)
print("Saved calibrated classifier ->", OUT)
