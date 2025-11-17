import os
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
import seaborn as sns

# File paths
DATA_DIR = "data"
TRUE_PATH = os.path.join(DATA_DIR, "True.csv")
FAKE_PATH = os.path.join(DATA_DIR, "Fake.csv")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Download stopwords (if not already)
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# -----------------------------
# 1. LOAD + MERGE DATA
# -----------------------------
df_true = pd.read_csv(TRUE_PATH)
df_fake = pd.read_csv(FAKE_PATH)

df_true["is_fake"] = 1  # Real
df_fake["is_fake"] = 0  # Fake

df = pd.concat([df_true, df_fake], ignore_index=True)
print("Merged dataset:", df.shape)

# -----------------------------
# 2. CLEAN TEXT FUNCTION
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)   # remove links
    text = re.sub(r"[^a-z\s]", " ", text)        # keep only letters
    text = re.sub(r"\s+", " ", text).strip()     # remove extra spaces
    return text

df["clean_title"] = df["title"].apply(clean_text)
df["clean_text"] = df["text"].apply(clean_text)

# -----------------------------
# 3. FEATURE ENGINEERING
# -----------------------------
df["Article_Length"] = df["clean_text"].apply(lambda x: len(x.split()))
df["Title_Length"] = df["clean_title"].apply(lambda x: len(x.split()))

def stopword_ratio(text):
    words = text.split()
    if len(words) == 0:
        return 0
    sw = [w for w in words if w in stop_words]
    return len(sw) / len(words)

df["StopWord_Ratio"] = df["clean_text"].apply(stopword_ratio)

df.to_csv(os.path.join(OUT_DIR, "processed_news.csv"), index=False)
print("Processed file saved.")

# -----------------------------
# 4. STATS
# -----------------------------
stats = df.groupby("is_fake")[["Article_Length","Title_Length","StopWord_Ratio"]].mean()
print(stats)

# -----------------------------
# 5. VISUALIZATIONS
# -----------------------------
sns.set(style="whitegrid")

plt.figure(figsize=(8,5))
sns.histplot(data=df, x="Title_Length", hue="is_fake", kde=True)
plt.title("Title Length (Fake vs Real)")
plt.savefig(os.path.join(OUT_DIR, "title_length_plot.png"))
plt.close()

plt.figure(figsize=(8,5))
sns.histplot(data=df, x="Article_Length", hue="is_fake", kde=True)
plt.title("Article Length (Fake vs Real)")
plt.savefig(os.path.join(OUT_DIR, "article_length_plot.png"))
plt.close()

plt.figure(figsize=(8,5))
sns.boxplot(data=df, x="is_fake", y="StopWord_Ratio")
plt.title("Stopword Ratio")
plt.savefig(os.path.join(OUT_DIR, "stopword_ratio_plot.png"))
plt.close()

print("Plots saved.")
