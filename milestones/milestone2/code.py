import pandas as pd
import numpy as np
import string
from sklearn.feature_extraction.text import TfidfVectorizer

train = pd.read_csv('/kaggle/input/comment-category-prediction-challenge/train.csv')

# Q1 answer is straightforward from exploration - empty/whitespace strings
nan_count = train['comment'].isna().sum()
whitespace_count = train['comment'].fillna('').str.strip().eq('').sum()
print("NaN:", nan_count)
print("Empty/whitespace:", whitespace_count)
# Q2 - most frequent month
train['created_date'] = pd.to_datetime(train['created_date'], utc=True)
month_counts = train['created_date'].dt.strftime('%B').str.lower().value_counts()
print(month_counts)
# Q3 - max total_emoticons
train['total_emoticons'] = train['emoticon_1'] + train['emoticon_2'] + train['emoticon_3']
print(train['total_emoticons'].max())
# Q4 - median char length for label == 3
label3 = train[train['label'] == 3].copy()
label3['comment'] = label3['comment'].fillna('')
label3['char_len'] = label3['comment'].str.len()
print(label3['char_len'].median())
# Q5 - min max scaled value for upvote = 10
upvote_min = train['upvote'].min()
upvote_max = train['upvote'].max()
scaled = (10 - upvote_min) / (upvote_max - upvote_min)
print(round(scaled, 4))
# Q6 - average word count for label == 1
label1 = train[train['label'] == 1].copy()
label1['comment'] = label1['comment'].fillna('')
label1['word_count'] = label1['comment'].str.split().str.len()
print(round(label1['word_count'].mean(), 2))
# Q7 - comments containing "Trump" case insensitive
print(train['comment'].fillna('').str.contains('trump', case=False, regex=False).sum())
# Q8 - words remaining after removing punctuation and stop words at index 0
stop_words = ['a', 'an', 'the', 'and', 'or', 'but', 'if', 'because', 'as', 'of',
              'at', 'by', 'for', 'with', 'about', 'to', 'from', 'up', 'on', 'in',
              'out', 'over', 'under', 'is', 'are', 'was', 'were', 'be', 'been',
              'being', 'have', 'has', 'had', 'do', 'does', 'did', 'it', 'its',
              'they', 'them', 'their', 'she', 'her', 'he', 'him', 'his', 'this',
              'that', 'which', 'who', 'whom', 'i', 'me', 'my', 'we', 'our',
              'you', 'your']

comment = str(train['comment'].iloc[0])
no_punct = comment.translate(str.maketrans('', '', string.punctuation))
tokens = no_punct.split()
filtered = [w for w in tokens if w.lower() not in stop_words]
print(filtered)
print(len(filtered))
# Q9 - total unique tokens after lowercase + whitespace tokenization
all_tokens = set()
for comment in train['comment'].fillna(''):
    all_tokens.update(comment.lower().split())
print(len(all_tokens))
# Q10 - number of tfidf features
tfidf = TfidfVectorizer(stop_words='english', min_df=5, ngram_range=(1, 2))
tfidf.fit(train['comment'].fillna(''))
print(len(tfidf.get_feature_names_out()))
