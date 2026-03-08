import string

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn import metrics
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

# nltk.download("stopwords")
# nltk.download('punkt_tab')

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

logreg = LogisticRegression(
    max_iter=200, C=1.0, class_weight="balanced", random_state=42
)
svm_clf = SVC(kernel="linear", probability=True)
mnb = MultinomialNB(alpha=1.0, fit_prior=True, class_prior=None)

models = {
    "LogReg": logreg,
    "SVM": svm_clf,
    "MultinomialNB": mnb,
}
models_value = list(models.values())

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

logreg.fit(X_vec, y)
mnb.fit(X_vec, y)


def cross_validation(model):
    y_pred_cv = cross_val_predict(model, X_vec, y, cv=cv, n_jobs=-1)
    return y_pred_cv


cross_validation(logreg)
cross_validation(mnb)


def predict_email(text, model):
    clean = preprocess_text(text)
    vec = vectorizer.transform([clean])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    label = "SPAM" if pred == 1 else "HAM"
    return label, prob.max(), prob


example_text = df["text"].iloc[3]

label, conf, prob = predict_email(example_text, logreg)
print(f"\nLOGREG Prediction: {label} (confidence {conf:.4f})")
print(f"LOGREG Probabilities [HAM, SPAM]: {prob.round(4)}")

label_mnb, conf_mnb, prob_mnb = predict_email(example_text, mnb)
print(f"\nMNB Prediction: {label_mnb} (confidence {conf_mnb:.4f})")
print(f"MNB Probabilities [HAM, SPAM]: {prob_mnb.round(4)}")


def models_confusion_matrix(model):
    model_name = None
    for key, val in models.items():
        if val == model:
            model_name = key
            break

    confusion_matrix = metrics.confusion_matrix(y, cross_validation(model))
    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        cbar_kws={"label": "Count"},
        linewidths=0.5,
        linecolor="white",
    )
    norm_cm = confusion_matrix / confusion_matrix.sum(axis=1)[:, np.newaxis] * 100

    for i in range(confusion_matrix.shape[0]):
        for j in range(confusion_matrix.shape[1]):
            percentage = norm_cm[i, j]
            text = f"{percentage:.1f}%" if percentage >= 1 else "<1%"
            ax.text(
                j + 0.5,
                i + 0.6,
                text,
                ha="center",
                va="center",
                color="white"
                if confusion_matrix[i, j] > confusion_matrix.max() * 0.3
                else "black",
                fontsize=10,
                # fontweight="bold",
            )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticklabels(["HAM", "SPAM"])
    ax.set_yticklabels(["HAM", "SPAM"])
    ax.set_title(f"{model_name} Confusion Matrix (5-fold CV)")

    plt.savefig(
        f"figures/{model_name}_confusion_matrix.png", dpi=300, bbox_inches="tight"
    )
    plt.close()


models_confusion_matrix(logreg)
models_confusion_matrix(mnb)

# --- TOP 20 --- LogReg

coef = logreg.coef_[0]
feature_names = vectorizer.get_feature_names_out()

word_coef_pairs = []
for i in range(len(feature_names)):
    word = feature_names[i]
    coefficient = coef[i]
    word_coef_pairs.append((word, coefficient))

top_spam = sorted(word_coef_pairs, key=lambda x: x[1], reverse=True)[:20]
top_ham = sorted(word_coef_pairs, key=lambda x: x[1])[:20]

print("TOP 20 SPAM WORDS")
for word, coef_value in top_spam:
    print(f"{word:15} -> {coef_value:.4f}")
print("TOP 20 HAM WORDS")
for word, coef_value in top_ham:
    print(f"{word:15} -> {coef_value:.4f}")
