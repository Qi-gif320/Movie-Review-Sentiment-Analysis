# Step 4: Train the four Naive Bayes models and evaluate them (default settings)
# Uses the features saved in Step 3 (.npz files)
import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, ComplementNB, GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ---------- Load labels (from the split files of Step 3) ----------
y_train = pd.read_csv("imdb_train.csv")["label"]
y_test = pd.read_csv("imdb_test.csv")["label"]
print("Train:", len(y_train), "| Test:", len(y_test))

# ---------- Load the saved features from Step 3 ----------
features = {
    "Count Vectorizer": (sparse.load_npz("X_train_count.npz"),
                         sparse.load_npz("X_test_count.npz")),
    "TF-IDF": (sparse.load_npz("X_train_tfidf.npz"),
               sparse.load_npz("X_test_tfidf.npz")),
}
for name, (A_train, A_test) in features.items():
    print(name, "-> train:", A_train.shape, "test:", A_test.shape)

# ---------- The four models from the paper ----------
def make_models():
    return {
        "Multinomial": MultinomialNB(),
        "Bernoulli": BernoulliNB(),
        "Gaussian": GaussianNB(),
        "Complement": ComplementNB(),
    }

def predict_in_batches(model, X, batch=5000):
    """Gaussian needs dense arrays; do it in small batches to save memory."""
    out = []
    for start in range(0, X.shape[0], batch):
        out.append(model.predict(X[start:start + batch].toarray()))
    return np.concatenate(out)

def evaluate(y_true, y_pred):
    """Accuracy, precision, recall and F1 in % (Eq. 3 to 6 of the paper)."""
    return [round(100 * accuracy_score(y_true, y_pred), 2),
            round(100 * precision_score(y_true, y_pred), 2),
            round(100 * recall_score(y_true, y_pred), 2),
            round(100 * f1_score(y_true, y_pred), 2)]

# ---------- Train and evaluate all 8 combinations ----------
rows = []
best_pred = None
for vec_name, (A_train, A_test) in features.items():
    for model_name, model in make_models().items():
        t0 = time.time()
        if model_name == "Gaussian":
            model.fit(A_train.toarray(), y_train)
            pred = predict_in_batches(model, A_test)
        else:
            model.fit(A_train, y_train)
            pred = model.predict(A_test)
        acc, prec, rec, f1 = evaluate(y_test, pred)
        rows.append([vec_name, model_name, acc, prec, rec, f1])
        print("%-17s %-12s acc=%.2f prec=%.2f rec=%.2f f1=%.2f (%.1fs)"
              % (vec_name, model_name, acc, prec, rec, f1, time.time() - t0))
        if vec_name == "TF-IDF" and model_name == "Multinomial":
            best_pred = pred

results = pd.DataFrame(rows, columns=["Vectorizer", "Model", "Accuracy", "Precision", "Recall", "F1"])

# ---------- Paper's accuracy (Tables 2 and 3) for comparison ----------
paper_acc = {("Count Vectorizer", "Multinomial"): 84.91, ("Count Vectorizer", "Bernoulli"): 85.01,
             ("Count Vectorizer", "Gaussian"): 74.71, ("Count Vectorizer", "Complement"): 84.91,
             ("TF-IDF", "Multinomial"): 85.77, ("TF-IDF", "Bernoulli"): 85.61,
             ("TF-IDF", "Gaussian"): 80.33, ("TF-IDF", "Complement"): 85.61}
results["Paper Acc"] = [paper_acc[(v, m)] for v, m in zip(results["Vectorizer"], results["Model"])]
results["Difference"] = (results["Accuracy"] - results["Paper Acc"]).round(2)

print("\n", results.to_string(index=False))
#results.to_csv("imdb_results_default.csv", index=False)

# ---------- Confusion matrix of one model (TP, TN, FP, FN) ----------
tn, fp, fn, tp = confusion_matrix(y_test, best_pred).ravel()
print("\nConfusion matrix: TF-IDF + Multinomial")
print("TN =", tn, " FP =", fp)
print("FN =", fn, " TP =", tp)
print("Accuracy check: (TP + TN) / total =", round(100 * (tp + tn) / (tp + tn + fp + fn), 2))