# ============================================================
# WEEK 2 — REAL-WORLD DATA PREPROCESSING PIPELINE
# Dataset     : Titanic (seaborn built-in)
# Internship  : Sohail Smart Solutions | AI & Data Track
# Author      : Easa (EN2214)
# ============================================================
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import os
import warnings
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

warnings.filterwarnings('ignore')
os.makedirs('data', exist_ok=True)
os.makedirs('outputs', exist_ok=True)

RANDOM_STATE = 42

# ============================================================
# STEP 1 — LOAD RAW DATA
# ============================================================
print("=" * 65)
print("STEP 1 : LOADING RAW DATASET")
print("=" * 65)

# seaborn ships a clean copy of the classic Titanic CSV
df_raw = sns.load_dataset('titanic')

# Keep only the core informative columns.
# Dropped columns and reasons:
#   'class'       → duplicate of 'pclass' in string form
#   'who'         → derived from sex + age (leakage risk)
#   'adult_male'  → derived from sex + age (leakage risk)
#   'deck'        → 77 % missing, not worth imputing
#   'embark_town' → duplicate of 'embarked'
#   'alive'       → duplicate of 'survived' in string form
#   'alone'       → derived from sibsp + parch (leakage risk)
KEEP_COLS = ['survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
df = df_raw[KEEP_COLS].copy()

print(f"\nRaw dataset shape : {df.shape[0]} rows  x  {df.shape[1]} columns")
print("\nFirst 5 rows of raw data:")
print(df.head().to_string())
print("\nColumn data types:")
print(df.dtypes.to_string())

# Save raw snapshot for documentation
df.to_csv('outputs/raw_dataset_snapshot.csv', index=False)


# ============================================================
# STEP 2 — DATA QUALITY REPORT
# ============================================================
print("\n" + "=" * 65)
print("STEP 2 : DATA QUALITY REPORT")
print("=" * 65)

missing_count = df.isnull().sum()
missing_pct   = (missing_count / len(df) * 100).round(2)

quality_report = pd.DataFrame({
    'dtype'         : df.dtypes,
    'missing_count' : missing_count,
    'missing_%'     : missing_pct,
    'unique_values' : df.nunique(),
    'example_values': [df[c].dropna().unique()[:3].tolist() for c in df.columns]
})
print("\nFull quality report:")
print(quality_report.to_string())

numerical_cols   = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
print(f"\nNumerical features   : {numerical_cols}")
print(f"Categorical features : {categorical_cols}")
print(f"\nNumerical summary statistics:")
print(df[numerical_cols].describe().round(3).to_string())

quality_report.to_csv('outputs/data_quality_report.csv')
print("\nData quality report saved → outputs/data_quality_report.csv")


# ============================================================
# STEP 3 — TRAIN / TEST SPLIT  (BEFORE any fitting)
# Doing this first is the single most important step for
# preventing data leakage. Imputers and scalers must only
# learn from training data.
# ============================================================
print("\n" + "=" * 65)
print("STEP 3 : TRAIN / TEST SPLIT")
print("=" * 65)

TARGET = 'survived'
X = df.drop(columns=[TARGET])
y = df[TARGET]

# stratify=y keeps the same survival ratio in both splits
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)
print(f"Training samples : {len(X_train)}  ({len(X_train)/len(X)*100:.1f} %)")
print(f"Test samples     : {len(X_test)}   ({len(X_test)/len(X)*100:.1f} %)")
print(f"Survival rate (train) : {y_train.mean():.4f}")
print(f"Survival rate (test)  : {y_test.mean():.4f}  ← stratification working")


# ============================================================
# STEP 4 — HANDLE MISSING VALUES
# Rule : fit imputers only on X_train, then transform X_test.
# ============================================================
print("\n" + "=" * 65)
print("STEP 4 : MISSING VALUE IMPUTATION")
print("=" * 65)

print("\nMissing counts before imputation (train set):")
print(X_train.isnull().sum().to_string())

# --- Age : median imputation ---
# Reason: Age is right-skewed (many young passengers).
#         Median is more robust than mean for skewed distributions.
# Alternative considered: KNN imputer — more accurate but adds
#         complexity and risk of leaking test patterns.
age_imputer = SimpleImputer(strategy='median')
X_train['age'] = age_imputer.fit_transform(X_train[['age']]).ravel()
X_test['age']  = age_imputer.transform(X_test[['age']]).ravel()
print(f"\nAge imputed with median: {age_imputer.statistics_[0]:.1f} years")

# --- Embarked : mode imputation ---
# Reason: Only 2 values are missing. Mode ('S') is the clear majority
#         class. Dropping 2 rows would be acceptable too, but
#         imputation wastes nothing.
emb_imputer = SimpleImputer(strategy='most_frequent')
X_train['embarked'] = emb_imputer.fit_transform(X_train[['embarked']]).ravel()
X_test['embarked']  = emb_imputer.transform(X_test[['embarked']]).ravel()
print(f"Embarked imputed with mode: '{emb_imputer.statistics_[0]}'")

# --- Fare : median imputation (precautionary) ---
# Titanic's fare has no training-set missing values, but we handle
# it anyway so the pipeline is robust to unseen test data.
fare_imputer = SimpleImputer(strategy='median')
X_train['fare'] = fare_imputer.fit_transform(X_train[['fare']]).ravel()
X_test['fare']  = fare_imputer.transform(X_test[['fare']]).ravel()
print(f"Fare imputed with median: {fare_imputer.statistics_[0]:.2f}")

print("\nMissing counts after imputation (train set):")
print(X_train.isnull().sum().to_string())


# ============================================================
# STEP 5 — CATEGORICAL ENCODING
# ============================================================
print("\n" + "=" * 65)
print("STEP 5 : CATEGORICAL ENCODING")
print("=" * 65)

# --- Sex : Label Encoding ---
# Reason: Sex is binary (male / female). Label encoding produces a
#         single binary column (0/1) which is compact and correct.
#         One-Hot would add a redundant column for a 2-class feature.
le_sex = LabelEncoder()
le_sex.fit(X_train['sex'])
X_train['sex'] = le_sex.transform(X_train['sex'])
X_test['sex']  = le_sex.transform(X_test['sex'])
mapping = dict(zip(le_sex.classes_, le_sex.transform(le_sex.classes_)))
print(f"\nSex label encoding mapping : {mapping}")

# --- Embarked : One-Hot Encoding ---
# Reason: Embarked has 3 unordered categories (C, Q, S).
#         Assigning integer labels (0,1,2) would imply a false
#         ordinal relationship. One-Hot avoids that.
#         drop_first=True drops one dummy to avoid multicollinearity.
X_train = pd.get_dummies(X_train, columns=['embarked'], prefix='emb', drop_first=True)
X_test  = pd.get_dummies(X_test,  columns=['embarked'], prefix='emb', drop_first=True)

# Align: test set might miss a rare category → fill with 0
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

print(f"Embarked one-hot columns added: {[c for c in X_train.columns if 'emb' in c]}")
print(f"\nFull feature list after encoding: {list(X_train.columns)}")


# ============================================================
# STEP 6 — FEATURE SCALING (Standardization)
# ============================================================
print("\n" + "=" * 65)
print("STEP 6 : FEATURE SCALING — STANDARDIZATION")
print("=" * 65)

# Scale only continuous numerical features.
# pclass is ordinal (1/2/3) and could also be scaled; we include
# it here for completeness. Encoded binary columns (sex, emb_*)
# do NOT need scaling.
# Reason for StandardScaler over MinMaxScaler: Fare has strong
# outliers (max ~512). StandardScaler is more robust to outliers
# than min-max normalization.
NUMERICAL_TO_SCALE = ['pclass', 'age', 'sibsp', 'parch', 'fare']

scaler = StandardScaler()
X_train[NUMERICAL_TO_SCALE] = scaler.fit_transform(X_train[NUMERICAL_TO_SCALE])
X_test[NUMERICAL_TO_SCALE]  = scaler.transform(X_test[NUMERICAL_TO_SCALE])

print(f"\nScaled features  : {NUMERICAL_TO_SCALE}")
print(f"Scaler means     : {dict(zip(NUMERICAL_TO_SCALE, scaler.mean_.round(3)))}")
print(f"Scaler std devs  : {dict(zip(NUMERICAL_TO_SCALE, scaler.scale_.round(3)))}")
print(f"\nPost-scaling train stats:")
print(X_train[NUMERICAL_TO_SCALE].describe().round(3).to_string())


# ============================================================
# STEP 7 — FINAL VALIDATION & SAVE
# ============================================================
print("\n" + "=" * 65)
print("STEP 7 : FINAL FEATURE MATRIX — VALIDATION")
print("=" * 65)

assert X_train.isnull().sum().sum() == 0, "FAIL: NaNs remain in X_train"
assert X_test.isnull().sum().sum() == 0,  "FAIL: NaNs remain in X_test"
assert list(X_train.columns) == list(X_test.columns), "FAIL: column mismatch"

print(f"X_train shape   : {X_train.shape}")
print(f"X_test  shape   : {X_test.shape}")
print(f"No missing values : PASS")
print(f"Column alignment  : PASS")
print(f"\nFinal X_train (first 5 rows):")
print(X_train.head().to_string())

# Save processed data
X_train.to_csv('data/X_train_processed.csv', index=False)
X_test.to_csv('data/X_test_processed.csv',   index=False)
y_train.to_csv('data/y_train.csv', index=False)
y_test.to_csv('data/y_test.csv',   index=False)
print("\nProcessed datasets saved to data/ folder")


# ============================================================
# STEP 8 — GENERATE VISUALIZATIONS (screenshots evidence)
# ============================================================
print("\n" + "=" * 65)
print("STEP 8 : GENERATING VISUALIZATION PLOTS")
print("=" * 65)

# --- Plot 1: Missing values heatmap (raw dataset) ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Missing Value Analysis — Titanic Dataset', fontsize=14, fontweight='bold')

# Bar chart
missing_pct_plot = (df.isnull().sum() / len(df) * 100)
colors = ['#e74c3c' if v > 0 else '#2ecc71' for v in missing_pct_plot]
axes[0].barh(missing_pct_plot.index, missing_pct_plot.values, color=colors)
axes[0].set_xlabel('Missing %')
axes[0].set_title('Missing Values per Column')
for i, (v, col) in enumerate(zip(missing_pct_plot.values, missing_pct_plot.index)):
    axes[0].text(v + 0.3, i, f'{v:.1f}%', va='center', fontsize=9)

# Heatmap
sns.heatmap(df.isnull(), cbar=False, yticklabels=False,
            cmap='YlOrRd', ax=axes[1])
axes[1].set_title('Missing Value Pattern (red = missing)')
axes[1].set_xlabel('Feature')
plt.tight_layout()
plt.savefig('outputs/fig1_missing_values.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: outputs/fig1_missing_values.png")

# --- Plot 2: Feature distributions (raw vs processed) ---
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle('Numerical Feature Distributions: Raw vs Standardized',
             fontsize=13, fontweight='bold')

raw_num = ['age', 'fare', 'sibsp', 'parch', 'pclass']
for i, col in enumerate(raw_num):
    ax = axes[i // 3][i % 3]
    raw_vals   = df[col].dropna()
    train_vals = X_train[col]
    ax.hist(raw_vals,   bins=30, alpha=0.5, color='steelblue', label='Raw')
    ax.hist(train_vals, bins=30, alpha=0.5, color='coral',     label='Scaled')
    ax.set_title(col)
    ax.legend(fontsize=8)
    ax.set_ylabel('Frequency')

# 6th subplot: survival class balance
axes[1][2].bar(['Did not survive', 'Survived'],
               [y_train.value_counts()[0], y_train.value_counts()[1]],
               color=['#e74c3c', '#2ecc71'])
axes[1][2].set_title('Target Class Balance')
axes[1][2].set_ylabel('Count')
plt.tight_layout()
plt.savefig('outputs/fig2_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: outputs/fig2_feature_distributions.png")

# --- Plot 3: Categorical encoding visualization ---
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle('Categorical Encoding Summary', fontsize=13, fontweight='bold')

df['sex'].value_counts().plot(kind='bar', ax=axes[0], color=['steelblue', 'coral'],
                               title='Raw: sex', rot=0)
axes[0].set_ylabel('Count')

# After encoding
pd.Series(X_train['sex']).value_counts().plot(
    kind='bar', ax=axes[1], color=['steelblue', 'coral'],
    title='Encoded: sex (0=female, 1=male)', rot=0)
axes[1].set_ylabel('Count')

# Embarked OHE
emb_cols = [c for c in X_train.columns if 'emb' in c]
X_train[emb_cols].sum().plot(kind='bar', ax=axes[2],
                              color='teal', title='One-Hot: embarked', rot=0)
axes[2].set_ylabel('Count')
plt.tight_layout()
plt.savefig('outputs/fig3_encoding.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: outputs/fig3_encoding.png")

# --- Plot 4: Final processed feature matrix heatmap ---
fig, ax = plt.subplots(figsize=(12, 6))
sample = X_train.head(30).astype(float)   # cast bool OHE columns to float
sns.heatmap(sample, cmap='coolwarm', center=0, ax=ax,
            linewidths=0.3, annot=False, cbar_kws={'label': 'Standardized / Encoded value'})
ax.set_title('Final Processed Feature Matrix — First 30 Training Rows',
             fontsize=12, fontweight='bold')
ax.set_xlabel('Feature')
ax.set_ylabel('Sample index')
plt.tight_layout()
plt.savefig('outputs/fig4_final_feature_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: outputs/fig4_final_feature_matrix.png")

print("\n" + "=" * 65)
print("PIPELINE COMPLETE. Data is model-ready.")
print("=" * 65)
