# Step 3: Train/test split and feature extraction (Count Vectorizer and TF-IDF)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import joblib
from scipy import sparse
# Load the cleaned data 
data = pd.read_csv("imdb_step2.csv")
X = data["clean_review"]      
y = data["label"]             
print("Total reviews:", len(data))

#  Part A: Train/test split  
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.25, random_state=42, stratify=y)

print("\nTraining reviews:", len(X_train))
print("Testing reviews :", len(X_test))
print("Train classes:\n", y_train.value_counts().to_string())
print("Test classes:\n", y_test.value_counts().to_string())

#  Small demo: how the two vectorizers work 
demo = ["good movie good acting", "bad movie", "good story"]
cv_demo = CountVectorizer()
tf_demo = TfidfVectorizer()
print("\nDEMO sentences:", demo)
print("Words:", list(cv_demo.fit(demo).get_feature_names_out()))
print("Count Vectorizer:\n", cv_demo.transform(demo).toarray())
tf_demo.fit(demo)
print("TF-IDF:\n", tf_demo.transform(demo).toarray().round(2))

# Part B: Feature extraction (5000 features, as in the paper) 
count_vec = CountVectorizer(max_features=5000)
tfidf_vec = TfidfVectorizer(max_features=5000)

# fit on TRAINING data only, then transform both train and test
X_train_count = count_vec.fit_transform(X_train)
X_test_count = count_vec.transform(X_test)

X_train_tfidf = tfidf_vec.fit_transform(X_train)
X_test_tfidf = tfidf_vec.transform(X_test)

print("\nCount Vectorizer  -> train:", X_train_count.shape, "test:", X_test_count.shape)
print("TF-IDF            -> train:", X_train_tfidf.shape, "test:", X_test_tfidf.shape)

# how sparse (mostly zeros) is the matrix?
zeros = 100 * (1 - X_train_count.nnz / (X_train_count.shape[0] * X_train_count.shape[1]))
print("Zeros in Count matrix: %.1f%%" % zeros)

words = count_vec.get_feature_names_out()
total = np.asarray(X_train_count.sum(axis=0)).ravel()
top = total.argsort()[::-1][:10]
print("\nTop 10 most frequent words:", [(words[i], int(total[i])) for i in top])
count_words = count_vec.get_feature_names_out()
tfidf_words = tfidf_vec.get_feature_names_out()

row = 0

print("\nReview 0 (first 100 chars):", X_train.iloc[row][:100])

cnt = X_train_count[row].toarray().ravel()
tfv = X_train_tfidf[row].toarray().ravel()

best = tfv.argsort()[::-1][:5]

print("Top 5 TF-IDF words in this review:")

for i in best:
    print("  %-12s count = %d, tf-idf = %.3f" %
          (tfidf_words[i], cnt[count_words.tolist().index(tfidf_words[i])]
           if tfidf_words[i] in count_words else 0, tfv[i]))

# ---------- Save the split for the next step ----------
pd.DataFrame({"clean_review": X_train, "label": y_train}).to_csv("imdb_train.csv", index=False)
pd.DataFrame({"clean_review": X_test, "label": y_test}).to_csv("imdb_test.csv", index=False)

# ---------- Save the extracted features for Step 4 ---------

sparse.save_npz("X_train_count.npz", X_train_count)
sparse.save_npz("X_test_count.npz", X_test_count)
sparse.save_npz("X_train_tfidf.npz", X_train_tfidf)
sparse.save_npz("X_test_tfidf.npz", X_test_tfidf)

joblib.dump(count_vec, "count_vectorizer.pkl")   # keeps the 5000-word vocabulary
joblib.dump(tfidf_vec, "tfidf_vectorizer.pkl")
print("\nFeatures saved: 4 .npz files and 2 .pkl files")