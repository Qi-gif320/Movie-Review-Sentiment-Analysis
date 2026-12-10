# Step 2: Preprocessing of IMDB reviews (follows Fig. 1 of the paper)
import re
import contractions
from collections import Counter
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from spellchecker import SpellChecker

nltk.download("stopwords")
nltk.download("wordnet")

# ---------- Load data from Step 1 ----------
data = pd.read_csv("imdb_step1.csv")

# ---------- Handle missing values ----------
print("Shape before:", data.shape)
data["review"] = data["review"].replace(r"^\s*$", pd.NA, regex=True)   # NEW: khali/space wale review ko bhi missing maano
print("Missing values before:\n", data[["review", "sentiment", "label"]].isnull().sum())   # NEW: sentiment bhi check

data = data.dropna(subset=["review"])                        # NEW: review nahi to row bekaar
missing_label = data["label"].isnull().sum()                 # NEW
data["label"] = data["label"].fillna(                        # NEW: label khali? sentiment se nikalo
    data["sentiment"].str.lower().str.strip().map({"negative": 0, "positive": 1})
)
print("Labels recovered from sentiment:", missing_label - data["label"].isnull().sum())   # NEW
data = data.dropna(subset=["label"]).reset_index(drop=True)  # NEW: ab bhi khali ho to drop
print("Shape after handling missing:", data.shape)

# ---------- Tools we need ----------
stop_words = set(stopwords.words("english"))   # common words like "the", "is"
stop_words -= {"not", "no", "nor"}             # negations ko bachao
lemmatizer = WordNetLemmatizer()               # converts words to base form
spell = SpellChecker()                         # finds spelling mistakes
spell.distance = 1                             # faster checking

# Small dictionary of informal (chat) words
chat_words = {"u": "you", "ur": "your", "plz": "please", "pls": "please",
              "thx": "thanks", "omg": "oh my god", "btw": "by the way",
              "idk": "i do not know", "gonna": "going to", "wanna": "want to",
              "luv": "love", "dont": "do not", "cant": "can not",
              "im": "i am", "ive": "i have", "didnt": "did not"}

# ---------- One function for each stage ----------
def clean_text(text):
    """Stage 1: expand contractions, remove HTML tags, links, hashtags, punctuation, numbers."""
    text = text.replace("’", "'")                  # curly apostrophe ko normal karo
    text = contractions.fix(text)                  # couldn't -> could not
    text = text.replace("cannot", "can not")       # mam ka "can not" format
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"[^A-Za-z\s]", " ", text)
    return " ".join(text.split())              # remove extra spaces

def remove_stopwords(text):
    """Stage 2: remove common words that carry little meaning."""
    words = text.split()
    kept = [w for w in words if w.lower() not in stop_words]
    return " ".join(kept)

def to_lowercase(text):
    """Stage 3: case folding."""
    return text.lower()

def lemmatize(text):
    """Stage 4: reduce each word to its base form."""
    words = text.split()
    return " ".join(lemmatizer.lemmatize(w) for w in words)

def find_spelling_fixes(texts):
    """Stage 5 (part 1): find wrong words and their corrections.
    Each UNIQUE word is checked only once, which makes it fast."""
    word_count = Counter(w for t in texts for w in t.split())
    fixes = {}
    for word, count in word_count.items():
        is_unknown = word not in spell.word_frequency
        is_rare = count <= 3          # frequent unknown words are usually names
        if is_unknown and is_rare:
            corrected = spell.correction(word)
            if corrected and corrected != word:
                fixes[word] = corrected
    return fixes

def fix_spelling(text, fixes):
    """Stage 5 (part 2): replace wrong words using the fixes dictionary."""
    return " ".join(fixes.get(w, w) for w in text.split())

def fix_chat_words(text):
    """Stage 6: replace informal words with proper words."""
    return " ".join(chat_words.get(w, w) for w in text.split())

# ---------- Run all stages in the paper's order ----------
text = data["review"]
text = text.apply(clean_text)
text = text.apply(remove_stopwords)
text = text.apply(to_lowercase)
text = text.apply(lemmatize)

fixes = find_spelling_fixes(text)
text = text.apply(lambda t: fix_spelling(t, fixes))
text = text.apply(fix_chat_words)

# ---------- Save ----------
data["clean_review"] = text
data = data[data["clean_review"].str.strip() != ""]    # drop empty reviews
data[["clean_review", "label"]].to_csv("imdb_step2.csv", index=False)

# ---------- Check ----------
print("Spelling corrections made:", len(fixes))
print("Final shape:", data.shape)
print("\nBefore:", pd.read_csv("imdb_step1.csv")["review"][1][:150])
print("After :", data["clean_review"].iloc[1][:150])

# ---------- Show ONE review after every stage ----------
review_no = 1864                               # change this number to see another review
one = pd.read_csv("imdb_step1.csv")["review"][review_no]

print("\n" + "=" * 60)
print("ORIGINAL        :", one[:250])

one = clean_text(one)
print("\nAfter stage 1 (cleaning)      :", one[:250])

one = remove_stopwords(one)
print("\nAfter stage 2 (stop words)    :", one[:250])

one = to_lowercase(one)
print("\nAfter stage 3 (lowercase)     :", one[:250])

one = lemmatize(one)
print("\nAfter stage 4 (lemmatization) :", one[:250])

one = fix_spelling(one, fixes)
print("\nAfter stage 5 (spelling)      :", one[:250])

one = fix_chat_words(one)
print("\nAfter stage 6 (chat words)    :", one[:250])