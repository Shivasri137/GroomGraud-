# train_beard_classifier.py
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

X = np.load(os.path.join(MODELS_DIR, "embeddings.npy"))
y = np.load(os.path.join(MODELS_DIR, "labels.npy"))

# train/val split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf = LogisticRegression(max_iter=2000)
clf.fit(X_train, y_train)

pred = clf.predict(X_val)
print("Val acc:", accuracy_score(y_val, pred))
print(classification_report(y_val, pred))

joblib.dump(clf, os.path.join(MODELS_DIR, "beard_clf.joblib"))
print("Saved classifier ->", os.path.join(MODELS_DIR, "beard_clf.joblib"))
