import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
#from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

data = pd.read_csv("balanced_dataset.csv")

#adding a text cleaning step before vectorization - just for better signal.
#removes punctuation and noise which it doesnt need
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)  # keep only letters and spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

data["text"] = data["text"].apply(clean_text)

'''
# Check label distribution
print("\nLabel distribution:")
print(data["label"].value_counts())
print(f"Total samples: {len(data)}")
print(f"Human-written (0): {sum(data['label'] == 0)}")
print(f"AI-generated (1): {sum(data['label'] == 1)}\n")
'''

X_train, X_test, y_train, y_test = train_test_split(
    data["text"], data["label"], test_size=0.2, random_state=42, stratify=data["label"]
)

vectorizer = TfidfVectorizer(max_features=15000, 
    ngram_range=(1,4),
    sublinear_tf=True,
    stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

'''
X_train - 80 % of your texts 

y_train - 80 % of their labels

X_test - 20 % of your texts 

y_test - 20 % of their labels 
'''

'''
clf = RandomForestClassifier(n_estimators=300, random_state=42)
clf.fit(X_train_vec, y_train)
'''
clf = LinearSVC()
clf.fit(X_train_vec, y_train)


y_pred = clf.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))

'''
scores = cross_val_score(clf, vectorizer.fit_transform(data["text"]), data["label"], cv=3)
print("Cross-val accuracy:", scores.mean())
'''

from sklearn.model_selection import StratifiedKFold, cross_val_score
X_all_vec = vectorizer.transform(data["text"])
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
scores = cross_val_score(clf, X_all_vec, data["label"], cv=cv)
print("Cross-val accuracy:", scores.mean())

import joblib

# saving the model and vectorizer
joblib.dump(clf, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model and vectorizer saved successfully.")
