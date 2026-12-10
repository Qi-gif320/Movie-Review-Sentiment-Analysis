import joblib
import pandas as pd
from sklearn.naive_bayes import MultinomialNB

# Choose the vectorizer that gave Multinomial its best result in step5
VECTORIZER_FILE = "tfidf_vectorizer.pkl"   # or "count_vectorizer.pkl"
BEST_ALPHA = 1.0                           # replace with your best alpha from GridSearchCV

train = pd.read_csv("imdb_train.csv")
vectorizer = joblib.load(VECTORIZER_FILE)

X_train = vectorizer.transform(train["clean_review"])
y_train = train["label"]

model = MultinomialNB(alpha=BEST_ALPHA)
model.fit(X_train, y_train)

joblib.dump(model, "multinomial_nb.pkl")
print("Saved multinomial_nb.pkl")
print("Classes:", model.classes_)