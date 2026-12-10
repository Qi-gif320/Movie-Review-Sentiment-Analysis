# Step 5: Hyperparameter tuning with GridSearchCV (Section 3.6 of the paper)
import time, tempfile
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, ComplementNB, GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ---------- Load the split from Step 3 ----------
train = pd.read_csv("imdb_train.csv")
test = pd.read_csv("imdb_test.csv")
X_train, y_train = train["clean_review"], train["label"]
X_test, y_test = test["clean_review"], test["label"]

def metrics(y_true, y_pred):
    """Accuracy, precision, recall, F1 in %."""
    return [round(100 * f(y_true, y_pred), 2)
            for f in (accuracy_score, precision_score, recall_score, f1_score)]

# ---------- Settings to search (the grid) ----------
alphas = [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0]       # smoothing
grids = {
    "Multinomial": (MultinomialNB(), {"model__alpha": alphas,
                                      "model__fit_prior": [True, False]}),
    "Bernoulli":   (BernoulliNB(),   {"model__alpha": alphas,
                                      "model__fit_prior": [True, False],
                                      "model__binarize": [0.0, 0.01, 0.05, 0.1]}),
    "Complement":  (ComplementNB(),  {"model__alpha": alphas,
                                      "model__fit_prior": [True, False],
                                      "model__norm": [False, True]}),
}
vectorizers = {"Count Vectorizer": CountVectorizer, "TF-IDF": TfidfVectorizer}
cache_dir = tempfile.mkdtemp()      # saves time: vectorizer is not refitted for every setting

rows = []

# ---------- Multinomial, Bernoulli, Complement: pipeline + GridSearchCV ----------
for vec_name, Vec in vectorizers.items():
    for model_name, (model, grid) in grids.items():
        t0 = time.time()
        pipe = Pipeline([("vec", Vec(max_features=5000)), ("model", model)], memory=cache_dir)
        gs = GridSearchCV(pipe, grid, cv=5, scoring="accuracy", n_jobs=-1)   # 5-fold CV on TRAINING data
        gs.fit(X_train, y_train)
        pred = gs.predict(X_test)                                            # test set used only once
        best = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        rows.append([vec_name, model_name] + metrics(y_test, pred) + [str(best)])
        print(vec_name, model_name, "->", rows[-1][2:], best, "(%.0fs)" % (time.time() - t0), flush=True)

# ---------- Gaussian: needs dense arrays, so it is handled separately ----------
for vec_name, Vec in vectorizers.items():
    t0 = time.time()
    vec = Vec(max_features=5000)
    A_train = vec.fit_transform(X_train).toarray().astype(np.float32)
    A_test = vec.transform(X_test)
    gs = GridSearchCV(GaussianNB(), {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1]},
                      cv=5, scoring="accuracy", n_jobs=1)
    gs.fit(A_train, y_train)
    pred = np.concatenate([gs.predict(A_test[i:i + 5000].toarray().astype(np.float32))
                           for i in range(0, A_test.shape[0], 5000)])
    rows.append([vec_name, "Gaussian"] + metrics(y_test, pred) + [str(gs.best_params_)])
    print(vec_name, "Gaussian ->", rows[-1][2:], gs.best_params_, "(%.0fs)" % (time.time() - t0), flush=True)

# ---------- Final table with the paper's accuracy ----------
results = pd.DataFrame(rows, columns=["Vectorizer", "Model", "Accuracy", "Precision", "Recall", "F1", "Best settings"])
paper_acc = {("Count Vectorizer", "Multinomial"): 84.91, ("Count Vectorizer", "Bernoulli"): 85.01,
             ("Count Vectorizer", "Gaussian"): 74.71, ("Count Vectorizer", "Complement"): 84.91,
             ("TF-IDF", "Multinomial"): 85.77, ("TF-IDF", "Bernoulli"): 85.61,
             ("TF-IDF", "Gaussian"): 80.33, ("TF-IDF", "Complement"): 85.61}
results["Paper Acc"] = [paper_acc[(v, m)] for v, m in zip(results["Vectorizer"], results["Model"])]
results["Difference"] = (results["Accuracy"] - results["Paper Acc"]).round(2)
print("\n", results.drop(columns="Best settings").to_string(index=False))
results.to_csv("imdb_results_tuned.csv", index=False)