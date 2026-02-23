import string

import pandas as pd
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

df = pd.read_csv("spam_ham_dataset.csv")
df["text"] = df["text"].apply(lambda x: x.replace("\r\n", " "))
print(df)
# df.info()  # to check for missing values

# Pre-processing
# Remove all the punctuation -> lowercase, steming process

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

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


clf = RandomForestClassifier(n_jobs=-1, random_state=42)
clf.fit(X_train_vec, y_train)

print("Accuracy on test:", clf.score(X_test_vec, y_test))


def predict_email(text):
    clean = preprocess_text(text)
    vec = vectorizer.transform([clean])
    pred = clf.predict(vec)[0]
    prob = clf.predict_proba(vec)[0]
    label = "SPAM" if pred == 1 else "HAM"
    return label, prob.max(), prob


#
# --- Example ---
#
example_text = df["text"].iloc[3]
label, confidence, probabilities = predict_email(example_text)

print("\nEmail Example:")
print(example_text[:200], "...")
print(f"Prediction: {label} (confidence {confidence:.4%})")
print(f"probability [HAM, SPAM] = {probabilities}")
