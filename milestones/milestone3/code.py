import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score
import scipy.sparse as sp

train = pd.read_csv('/kaggle/input/comment-category-prediction-challenge/train.csv')

X = train.drop('label', axis=1)
y = train['label']

# ─── Q1: Split 80/20 ────────────────────────────────────────────────────────
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

a, b = X_train.shape
c, d = X_val.shape
print(f"X_train shape: {X_train.shape}")
print(f"X_val shape:   {X_val.shape}")
print(f"a + c = {a + c}")
# ─── Q2: Most frequent month in X_train ─────────────────────────────────────
X_train = X_train.copy()
X_val = X_val.copy()

X_train['created_date'] = pd.to_datetime(X_train['created_date'], utc=True)
X_val['created_date'] = pd.to_datetime(X_val['created_date'], utc=True)

X_train['day']   = X_train['created_date'].dt.day
X_train['month'] = X_train['created_date'].dt.month
X_train['year']  = X_train['created_date'].dt.year

X_val['day']   = X_val['created_date'].dt.day
X_val['month'] = X_val['created_date'].dt.month
X_val['year']  = X_val['created_date'].dt.year

most_freq_month = X_train['month'].value_counts().idxmax()
month_name = pd.Timestamp(2024, most_freq_month, 1).strftime('%B')
print(f"Most frequent month in X_train: {month_name} (month {most_freq_month})")
# ─── Q3: Impute categoricals with 'none', then OHE religion/gender/race ─────
cat_cols = ['race', 'religion', 'gender']

for col in X_train.select_dtypes(include='object').columns:
    X_train[col] = X_train[col].fillna('none')
    X_val[col]   = X_val[col].fillna('none')

ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
ohe.fit(X_train[cat_cols])

ohe_train = pd.DataFrame(ohe.transform(X_train[cat_cols]), 
                          columns=ohe.get_feature_names_out(cat_cols),
                          index=X_train.index)
ohe_val   = pd.DataFrame(ohe.transform(X_val[cat_cols]), 
                          columns=ohe.get_feature_names_out(cat_cols),
                          index=X_val.index)

X_train_ohe = X_train.drop(columns=cat_cols).join(ohe_train)
X_val_ohe   = X_val.drop(columns=cat_cols).join(ohe_val)

print(f"X_train shape after OHE: {X_train_ohe.shape}")
print(f"b = {X_train_ohe.shape[1]}")
# ─── Q4: CountVectorizer on 'comment', sum of counts at index 1 ──────────────
cv = CountVectorizer()
cv.fit(X_train['comment'].fillna(''))

cv_train = cv.transform(X_train['comment'].fillna(''))
cv_val   = cv.transform(X_val['comment'].fillna(''))

sum_idx1 = cv_train[1].sum()
print(f"Sum of counts at index 1 (second row): {sum_idx1}")
# ─── Q5: disability → int, sum across train+val ──────────────────────────────
X_train['disability'] = X_train['disability'].astype(int)
X_val['disability']   = X_val['disability'].astype(int)

total_disability = X_train['disability'].sum() + X_val['disability'].sum()
print(f"Sum of disability values (train + val): {total_disability}")
# ─── Q6: StandardScaler on numeric features (drop datetime cols first) ────────
X_train_scaled = X_train.copy()
X_val_scaled   = X_val.copy()

# drop datetime cols
datetime_cols = X_train_scaled.select_dtypes(include=['datetime64[ns, UTC]', 'datetime64[ns]']).columns.tolist()
X_train_scaled = X_train_scaled.drop(columns=datetime_cols)
X_val_scaled   = X_val_scaled.drop(columns=datetime_cols)

# only numeric
num_cols = X_train_scaled.select_dtypes(include='number').columns.tolist()

scaler = StandardScaler()
scaler.fit(X_train_scaled[num_cols])

print(f"Number of features seen during fit: {scaler.n_features_in_}")
# ─── Q7–Q8: MultinomialNB with TfidfVectorizer ───────────────────────────────
# Fresh split on raw data
train_raw = pd.read_csv('/kaggle/input/comment-category-prediction-challenge/train.csv')

X = train_raw.drop('label', axis=1)
y = train_raw['label']

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
X_train = X_train.copy()
X_val   = X_val.copy()

# Step 0: Impute with most_frequent, then abs() for negatives
num_cols_raw = X_train.select_dtypes(include='number').columns.tolist()
imputer = SimpleImputer(strategy='most_frequent')
imputer.fit(X_train[num_cols_raw])
X_train[num_cols_raw] = np.abs(imputer.transform(X_train[num_cols_raw]))
X_val[num_cols_raw]   = np.abs(imputer.transform(X_val[num_cols_raw]))

# Step 1: Date features
for df in [X_train, X_val]:
    df['created_date'] = pd.to_datetime(df['created_date'], utc=True)
    df['day']   = df['created_date'].dt.day
    df['month'] = df['created_date'].dt.month
    df['year']  = df['created_date'].dt.year
    df.drop(columns=['created_date'], inplace=True)

# Step 2: TF-IDF on comment
tfidf = TfidfVectorizer(stop_words='english')
tfidf.fit(X_train['comment'].fillna(''))

tfidf_train = tfidf.transform(X_train['comment'].fillna(''))
tfidf_val   = tfidf.transform(X_val['comment'].fillna(''))

X_train.drop(columns=['comment'], inplace=True)
X_val.drop(columns=['comment'], inplace=True)

# Step 3: OHE categorical features
cat_cols = X_train.select_dtypes(include='object').columns.tolist()
for col in cat_cols:
    X_train[col] = X_train[col].fillna('none')
    X_val[col]   = X_val[col].fillna('none')

ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
ohe.fit(X_train[cat_cols])

ohe_train = ohe.transform(X_train[cat_cols])
ohe_val   = ohe.transform(X_val[cat_cols])

X_train.drop(columns=cat_cols, inplace=True)
X_val.drop(columns=cat_cols, inplace=True)

# Convert disability to int
X_train['disability'] = X_train['disability'].astype(int)
X_val['disability']   = X_val['disability'].astype(int)

# Stack everything into sparse matrices
X_train_final = sp.hstack([sp.csr_matrix(X_train.values), tfidf_train, ohe_train])
X_val_final   = sp.hstack([sp.csr_matrix(X_val.values),   tfidf_val,   ohe_val])

# Train MultinomialNB
mnb = MultinomialNB()
mnb.fit(X_train_final, y_train)

train_preds = mnb.predict(X_train_final)
val_preds   = mnb.predict(X_val_final)

train_f1 = f1_score(y_train, train_preds, average='macro')
val_f1   = f1_score(y_val,   val_preds,   average='macro')

print(f"Train Macro F1: {round(train_f1, 4)}")
print(f"Val   Macro F1: {round(val_f1,   4)}")
# ─── Q9–Q10: Same but with is_weekend feature ────────────────────────────────
train_raw = pd.read_csv('/kaggle/input/comment-category-prediction-challenge/train.csv')
X = train_raw.drop('label', axis=1)
y = train_raw['label']

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
X_train = X_train.copy()
X_val   = X_val.copy()

# Step 0: Impute + abs
num_cols_raw = X_train.select_dtypes(include='number').columns.tolist()
imputer = SimpleImputer(strategy='most_frequent')
imputer.fit(X_train[num_cols_raw])
X_train[num_cols_raw] = np.abs(imputer.transform(X_train[num_cols_raw]))
X_val[num_cols_raw]   = np.abs(imputer.transform(X_val[num_cols_raw]))

# Step 1: Date features
for df in [X_train, X_val]:
    df['created_date'] = pd.to_datetime(df['created_date'], utc=True)
    df['day']          = df['created_date'].dt.day
    df['month']        = df['created_date'].dt.month
    df['year']         = df['created_date'].dt.year
    df.drop(columns=['created_date'], inplace=True)

# Step 2: is_weekend (based on day of week from original date — we need to rederive)
# Re-parse from raw since we dropped created_date already — let's use day/month/year
# Actually easier: extract weekday during date parsing before dropping
train_raw2 = pd.read_csv('/kaggle/input/comment-category-prediction-challenge/train.csv')
dates = pd.to_datetime(train_raw2['created_date'], utc=True)
weekday_series = dates.dt.dayofweek  # 0=Mon ... 5=Sat, 6=Sun

train_idx = X_train.index
val_idx   = X_val.index

X_train['is_weekend'] = weekday_series.loc[train_idx].apply(lambda x: 1 if x >= 5 else 0).values
X_val['is_weekend']   = weekday_series.loc[val_idx].apply(lambda x: 1 if x >= 5 else 0).values

# Step 3: TF-IDF on comment
tfidf = TfidfVectorizer(stop_words='english')
tfidf.fit(X_train['comment'].fillna(''))

tfidf_train = tfidf.transform(X_train['comment'].fillna(''))
tfidf_val   = tfidf.transform(X_val['comment'].fillna(''))

X_train.drop(columns=['comment'], inplace=True)
X_val.drop(columns=['comment'], inplace=True)

# Step 4: OHE all categoricals including is_weekend
cat_cols = X_train.select_dtypes(include='object').columns.tolist()
cat_cols_with_weekend = cat_cols + ['is_weekend']

for col in cat_cols:
    X_train[col] = X_train[col].fillna('none')
    X_val[col]   = X_val[col].fillna('none')

ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
ohe.fit(X_train[cat_cols_with_weekend])

ohe_train = ohe.transform(X_train[cat_cols_with_weekend])
ohe_val   = ohe.transform(X_val[cat_cols_with_weekend])

X_train.drop(columns=cat_cols_with_weekend, inplace=True)
X_val.drop(columns=cat_cols_with_weekend, inplace=True)

# disability to int
X_train['disability'] = X_train['disability'].astype(int)
X_val['disability']   = X_val['disability'].astype(int)

# Stack
X_train_final = sp.hstack([sp.csr_matrix(X_train.values), tfidf_train, ohe_train])
X_val_final   = sp.hstack([sp.csr_matrix(X_val.values),   tfidf_val,   ohe_val])

# Train
mnb2 = MultinomialNB()
mnb2.fit(X_train_final, y_train)

train_preds2 = mnb2.predict(X_train_final)
val_preds2   = mnb2.predict(X_val_final)

train_f1_2 = f1_score(y_train, train_preds2, average='macro')
val_f1_2   = f1_score(y_val,   val_preds2,   average='macro')

print(f"Train Macro F1 (with is_weekend): {round(train_f1_2, 4)}")
print(f"Val   Macro F1 (with is_weekend): {round(val_f1_2,   4)}")
