import joblib
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Best result from step5: TF-IDF + Multinomial, {'alpha': 5.0, 'fit_prior': True}
VECTORIZER_FILE = "tfidf_vectorizer.pkl"
BEST_ALPHA = 5.0
BEST_FIT_PRIOR = True

train = pd.read_csv("imdb_train.csv")
test = pd.read_csv("imdb_test.csv")
vectorizer = joblib.load(VECTORIZER_FILE)

X_train = vectorizer.transform(train["clean_review"])
y_train = train["label"]
X_test = vectorizer.transform(test["clean_review"])
y_test = test["label"]

model = MultinomialNB(alpha=BEST_ALPHA, fit_prior=BEST_FIT_PRIOR)
model.fit(X_train, y_train)

# Sanity check: should be close to 85.18 from your step5 results
acc = accuracy_score(y_test, model.predict(X_test)) * 100
print(f"Test accuracy: {acc:.2f}%")

joblib.dump(model, "multinomial_nb.pkl")
print("Saved multinomial_nb.pkl")
print("Classes:", model.classes_)