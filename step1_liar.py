

import csv
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# 1. load data (no header row, column 1 is label, column 2 is statement)
def load(file):
    df = pd.read_csv(file, sep="\t", header=None, quoting=csv.QUOTE_NONE)
    df = df[[1, 2]]
    df.columns = ["label", "statement"]
    return df


train = load("train.tsv")
test = load("test.tsv")
print("train:", train.shape, "test:", test.shape)
print(train["label"].value_counts())

# 2. change 6 labels into 2 (1 = fake, 0 = real)
fake_labels = ["pants-fire", "false", "barely-true"]
train["target"] = train["label"].isin(fake_labels).astype(int)
test["target"] = test["label"].isin(fake_labels).astype(int)


# 3. clean text
def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # numbers matter in claims
    return " ".join(text.split())


train["statement"] = train["statement"].apply(clean)
test["statement"] = test["statement"].apply(clean)

# 4. convert text to numbers
tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
X_train = tfidf.fit_transform(train["statement"])
X_test = tfidf.transform(test["statement"])


model = LogisticRegression(max_iter=1000)
model.fit(X_train, train["target"])

pred = model.predict(X_test)
print("accuracy:", accuracy_score(test["target"], pred))
print(classification_report(test["target"], pred, target_names=["real", "fake"]))
