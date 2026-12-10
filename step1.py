#Step 1: Dataset Collection and Loading (IMDB)
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the dataset (the file you downloaded earlier)
df = pd.read_csv("imdb_raw.csv")

# 2. Look at the data (matches Fig. 2 in the paper)
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# 3. Check for missing values
print("\nMissing values:\n", df.isnull().sum())

# 4. Check class balance (matches Fig. 3 in the paper)
print("\nClass distribution:\n", df["sentiment"].value_counts())

# 5. Check duplicates and review length
print("\nDuplicate reviews:", df.duplicated().sum())
print("\nAverage review length (words):", round(df["review"].str.split().str.len().mean(), 1))

df["sentiment"].value_counts().plot(kind="bar", color=["#4472C4", "#ED7D31"])
plt.title("Class distribution in IMDB dataset")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)

# 6. Remove duplicates
df = df.drop_duplicates().reset_index(drop=True)
print("\nShape after removing duplicates:", df.shape)

# 7. Encode labels: negative = 0, positive = 1
df["label"] = df["sentiment"].map({"negative": 0, "positive": 1})
print(df["label"].value_counts())
print(df[["sentiment", "label"]].head())

# 8. Save for the next step
df.to_csv("imdb_step1.csv", index=False)
plt.show()