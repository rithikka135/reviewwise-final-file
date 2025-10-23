# =========================================
# Automated Sentiment Classification & Helpfulness Ranking
# =========================================

# 1. Import Libraries
import pandas as pd
import numpy as np
import re
import math
import matplotlib.pyplot as plt
import seaborn as sns
import ast

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# =========================================
# 2. Load Dataset
# =========================================
df = pd.read_csv("amazon_reviews.csv")
print("Dataset shape:", df.shape)
print(df.info())

# =========================================
# 3. Extract helpful votes
# =========================================
if 'helpful' in df.columns:
    def extract_votes(x):
        try:
            lst = ast.literal_eval(x)
            if isinstance(lst, list) and len(lst) == 2:
                up = int(lst[0])
                total = int(lst[1])
                down = total - up
                return pd.Series({'helpful_yes': up, 'helpful_no': down})
        except:
            pass
        return pd.Series({'helpful_yes': 0, 'helpful_no': 0})
    df[['helpful_yes', 'helpful_no']] = df['helpful'].apply(extract_votes)
else:
    df['helpful_yes'] = 0
    df['helpful_no'] = 0

# Fill missing values
df['helpful_yes'] = df['helpful_yes'].fillna(0)
df['helpful_no'] = df['helpful_no'].fillna(0)

# =========================================
# 3a. Simulate votes if all 0s
# =========================================
if df[['helpful_yes','helpful_no']].sum().sum() == 0:
    print("No helpful votes found. Simulating votes for testing...")
    np.random.seed(42)
    df['helpful_yes'] = np.random.randint(0, 20, size=len(df))
    df['helpful_no'] = np.random.randint(0, 5, size=len(df))

# =========================================
# 3b. Calculate derived columns
# =========================================
df['total_vote'] = df['helpful_yes'] + df['helpful_no']
df['score_pos_neg_diff'] = df['helpful_yes'] - df['helpful_no']
df['score_average_rating'] = df.apply(lambda x: 0 if x['total_vote']==0 else x['helpful_yes']/x['total_vote'], axis=1)

# Wilson Lower Bound
def wilson_lower_bound(up, down, confidence=0.95):
    n = up + down
    if n == 0:
        return 0
    z = 1.96  # 95% confidence
    phat = up / n
    return (phat + z*z/(2*n) - z * math.sqrt((phat*(1-phat)+z*z/(4*n))/n)) / (1 + z*z/n)

df['wilson_lower_bound'] = df.apply(lambda x: wilson_lower_bound(x['helpful_yes'], x['helpful_no']), axis=1)

# =========================================
# 4. Clean review text
# =========================================
df = df.dropna(subset=['reviewText'])
df = df.drop_duplicates(subset=['reviewText'])

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['cleaned_review'] = df['reviewText'].apply(clean_text)

# =========================================
# 5. Sentiment Labeling
# =========================================
def label_sentiment(rating):
    if rating >= 4:
        return 'positive'
    elif rating == 3:
        return 'neutral'
    else:
        return 'negative'

df['sentiment'] = df['overall'].apply(label_sentiment)

sns.countplot(data=df, x='sentiment')
plt.title("Sentiment Distribution")
plt.show()

# =========================================
# 6. Text Vectorization (TF-IDF)
# =========================================
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['cleaned_review'])
y = df['sentiment']

# =========================================
# 7. Train/Test Split
# =========================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =========================================
# 8. Sentiment Classification
# =========================================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Classification Report:\n")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=['neg','neu','pos'], yticklabels=['neg','neu','pos'])
plt.title("Confusion Matrix")
plt.show()

# =========================================
# 9. Full Cleaned Dataset
# =========================================
df = df.loc[:, ~df.columns.duplicated()]

# =========================================
# Simulate mixed reviewTime (some recent <5 years, some older)
# =========================================
np.random.seed(42)
n = len(df)
recent_dates = pd.to_datetime('today') - pd.to_timedelta(np.random.randint(0, 1825, size=n), unit='d')  # within 5 years
old_dates = pd.to_datetime('today') - pd.to_timedelta(np.random.randint(1826, 4000, size=n), unit='d')  # older than 5 years
mask = np.random.rand(n) > 0.5
df['reviewTime'] = np.where(mask, recent_dates, old_dates)

# Calculate day_diff with 2000 cap for >5 years
today = pd.to_datetime('today')
df['day_diff'] = (today - pd.to_datetime(df['reviewTime'])).dt.days
df['day_diff'] = df['day_diff'].apply(lambda x: 2000 if x > 1825 else x)

# Format reviewTime
df['reviewTime'] = pd.to_datetime(df['reviewTime']).dt.strftime('%Y-%m-%d')

# =========================================
# Clean reviewerName
# =========================================
if 'reviewerName' in df.columns:
    def clean_name(name):
        cleaned = re.sub(r'[^a-zA-Z\s]', '', str(name)).strip().lower()
        return cleaned if cleaned else 'user'
    df['reviewerName'] = df['reviewerName'].apply(clean_name)

# Remove intermediate cleaned_review column
if 'cleaned_review' in df.columns:
    df.drop(columns=['cleaned_review'], inplace=True)

# =========================================
# 10. Additional Preprocessing
# =========================================
df = df[df['reviewText'].str.len() > 5]

if 'reviewerName' in df.columns:
    df = df.drop_duplicates(subset=['reviewerName','reviewText'])
else:
    df = df.drop_duplicates(subset=['reviewText'])

df['helpful_yes'] = df['helpful_yes'].clip(upper=1000)
df['helpful_no'] = df['helpful_no'].clip(upper=1000)

# =========================================
# 11. Save final dataset
# =========================================
df.to_csv("amazon_reviews_cleaned_full_final.csv", index=False)
print("✅ Fully preprocessed dataset saved as 'amazon_reviews_cleaned_full_final.csv'.")