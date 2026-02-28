import string

import pandas as pd
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.svm import SVC

df = pd.read_csv("spam_ham_dataset.csv")
df["text"] = df["text"].apply(lambda x: x.replace("\r\n", " "))
print(df)

stemmer = PorterStemmer()
stopwords_set = set(stopwords.words("english"))


def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stopwords_set]
    return " ".join(words)


df["clean_text"] = df["text"].apply(preprocess_text)

X = df["clean_text"]
y = df["label_num"]

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_vec = vectorizer.fit_transform(X)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

logreg = LogisticRegression(max_iter=200, C=1.0)
svm_clf = SVC(kernel="linear", probability=True)

models = {"LogReg": logreg, "SVM": svm_clf}

scoring = ["accuracy", "precision", "recall", "f1"]

for name, model in models.items():
    print(f"\n-> {name}")

    cv_results = cross_validate(
        model, X_vec, y, cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False
    )

    for metric in scoring:
        mean = cv_results[f"test_{metric}"].mean()
        std = cv_results[f"test_{metric}"].std()
        print(f"{metric:10} -> {mean:.4f} +- {std:.4f}")

    y_pred_cv = cross_val_predict(model, X_vec, y, cv=cv, n_jobs=-1)
    print("\nClassification Report (CV aggregated):")
    print(classification_report(y, y_pred_cv, target_names=["HAM", "SPAM"], digits=4))

final_model = LogisticRegression(
    max_iter=1000, C=1.0, class_weight="balanced", random_state=42
)
final_model.fit(X_vec, y)


def predict_email(text, model=final_model):
    clean = preprocess_text(text)
    vec = vectorizer.transform([clean])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    label = "SPAM" if pred == 1 else "HAM"
    return label, prob.max(), prob


example_text = df["text"].iloc[3]
label, conf, prob = predict_email(example_text)
print(f"\nPrediction: {label} (confidence {conf:.4f})")
print(f"Probabilities [HAM, SPAM]: {prob.round(4)}")
