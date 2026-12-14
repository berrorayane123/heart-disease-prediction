"""
Predicting Cardiovascular Disease with Machine Learning
Author: Rayane Berro

Python script version of heart_disease_project.ipynb (same code, same results).
Run it from the folder that contains cardio.csv:   python heart_disease_project.py
Charts open in windows; close each one to continue.
"""

# %% [markdown]
# # Predicting Cardiovascular Disease with Machine Learning
# ### An end-to-end, explainable and medically-aware AI pipeline
#
# **Author:** Rayane Berro
# **Topic:** Patient's Sickness Prediction (Topic 2)
# **Dataset:** `cardio.csv` — 70,000 patients, 11 medical features + 1 target
#
# ---
#
# ## 0. Introduction
#
# Cardiovascular diseases (CVDs) are the **number 1 cause of death in the world**, with about **17.9 million deaths every year** (WHO).
# Many of these deaths could be prevented if people at risk were detected early.
#
# **Goal of this project:** build a model that looks at simple information collected during a routine medical exam
# (age, blood pressure, cholesterol, weight, …) and predicts whether a patient **has cardiovascular disease (1) or not (0)**.
#
# This is a **binary classification** problem (two possible answers: yes / no).
#
# ### What makes this project different
# A simple project would stop at "train a model, show accuracy". This project goes further:
#
# | Level | What we do | Why it matters |
# |---|---|---|
# | 1. Solid base | Careful cleaning with a *cleaning log*, statistical tests | Garbage in → garbage out |
# | 2. Medical features | BMI, pulse pressure, mean arterial pressure, official blood-pressure stages | Uses domain knowledge, not only code |
# | 3. Strong models | 7 models, cross-validation, automatic hyper-parameter tuning, stacking ensemble | Fair and robust comparison |
# | 4. Trust & impact | Explainability (Shapley values), medical decision threshold, calibration, fairness check, risk calculator | A model doctors could actually trust |
#
# ### Plan of the notebook
# 1. Load and understand the data
# 2. Data cleaning (with a cleaning log)
# 3. Feature engineering (medical features)
# 4. Exploratory Data Analysis (charts)
# 5. Statistical tests
# 6. Modelling: 7 baseline models
# 7. Hyper-parameter tuning + stacking
# 8. Medical decision threshold & calibration
# 9. Final evaluation on unseen test data
# 10. Explainability (why does the model decide?)
# 11. Fairness check (men vs women)
# 12. Heart-risk calculator
# 13. Conclusion, limitations and future work

# %% [markdown]
# ## 1. Load and understand the data
#
# ### 1.1 Import the libraries
# - **pandas / numpy**: tables and numbers
# - **matplotlib / seaborn**: charts
# - **scipy**: statistical tests
# - **scikit-learn**: machine-learning models and tools

# %%
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

pd.set_option("display.max_columns", 50)
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 100

RANDOM_STATE = 42   # fixed seed so every result can be reproduced exactly
np.random.seed(RANDOM_STATE)

# %% [markdown]
# ### 1.2 Load the dataset

# %%
df_raw = pd.read_csv("cardio.csv")
print("Shape:", df_raw.shape, "→", df_raw.shape[0], "patients and", df_raw.shape[1], "columns")
print(df_raw.head())

# %% [markdown]
# ### 1.3 What does each column mean?
#
# | Column | Meaning | Type |
# |---|---|---|
# | `id` | patient number (not useful for prediction) | identifier |
# | `age` | age **in days** | numeric |
# | `gender` | 1 = woman, 2 = man (we verify this below) | categorical |
# | `height` | height in cm | numeric |
# | `weight` | weight in kg | numeric |
# | `ap_hi` | **systolic** blood pressure (the "top" number, e.g. 120) | numeric |
# | `ap_lo` | **diastolic** blood pressure (the "bottom" number, e.g. 80) | numeric |
# | `cholesterol` | 1 normal, 2 above normal, 3 well above normal | ordinal |
# | `gluc` | glucose: 1 normal, 2 above normal, 3 well above normal | ordinal |
# | `smoke` | smokes? 0/1 (self-reported) | binary |
# | `alco` | drinks alcohol? 0/1 (self-reported) | binary |
# | `active` | physically active? 0/1 (self-reported) | binary |
# | `cardio` | **TARGET**: has cardiovascular disease? 0/1 | binary |

# %%
df_raw.info()

# %%
print(df_raw.describe().T.round(2))

# %% [markdown]
# **First observations (problems we must fix):**
# - `age` is in **days** (e.g. 18,393) → hard to read; we will convert it to **years**.
# - `ap_hi` (systolic) goes from **-150 to 16,020** and `ap_lo` from **-70 to 11,000**. Blood pressure can never be negative, and 16,020 is impossible → **data-entry errors**.
# - `height` goes down to **55 cm** and `weight` down to **10 kg** for adults → also errors.

# %% [markdown]
# ### 1.4 Missing values, duplicates and target balance

# %%
print("Missing values per column:\n", df_raw.isna().sum().to_string(), sep="")
print("\nDuplicated rows (ignoring id):", df_raw.drop(columns="id").duplicated().sum())

# %%
counts = df_raw["cardio"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5, 3.5))
bars = ax.bar(["No disease (0)", "Disease (1)"], counts.values, color=["#66c2a5", "#fc8d62"])
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 400, f"{v:,}\n({v / len(df_raw):.1%})", ha="center")
ax.set_title("Target balance: the dataset is almost perfectly balanced")
ax.set_ylim(0, counts.max() * 1.2)
ax.set_ylabel("Number of patients")
plt.show()

# %% [markdown]
# ✅ **No missing values.**
# The target is **balanced (≈50% / 50%)** → accuracy is a meaningful metric and we do **not** need oversampling (like SMOTE).
# ⚠️ A few duplicated rows and many impossible values → cleaning needed.

# %% [markdown]
# ### 1.5 Which gender code is women?
# The dataset documentation does not say. We can find out with the data: men are on average taller than women.

# %%
print(df_raw.groupby("gender")[["height", "weight"]].mean().round(1))

# %% [markdown]
# Code **1** has an average height of ~161 cm and code **2** ~170 cm → **1 = woman, 2 = man**.

# %% [markdown]
# ## 2. Data cleaning
#
# **Idea:** a model learns from examples. If some examples are impossible (blood pressure of 16,020), the model learns nonsense.
# We remove rows that are **medically impossible**, using clear rules, and we keep a **cleaning log** that counts how many rows each rule removes.
#
# | Rule | Reason |
# |---|---|
# | Remove duplicated rows | the same patient counted twice adds no information |
# | 70 ≤ `ap_hi` ≤ 250 | systolic pressure outside this range is not survivable / is a typo (e.g. 16020 = 160 with extra digits) |
# | 40 ≤ `ap_lo` ≤ 150 | same for diastolic pressure |
# | `ap_hi` > `ap_lo` | the top number is **always** higher than the bottom number |
# | 120 ≤ `height` ≤ 220 cm | adult heights |
# | 30 ≤ `weight` ≤ 200 kg | adult weights |
# | 12 ≤ BMI ≤ 60 | removes absurd height/weight combinations |
#
# We **remove** these rows instead of "fixing" them, because we cannot know the true value. We still keep **~97% of the data**.

# %%
df = df_raw.drop(columns="id").copy()
log = [("Original data", len(df))]

def apply_rule(data, mask, name):
    """Keep only the rows where mask is True and record how many were removed."""
    data = data[mask]
    log.append((name, len(data)))
    return data

df = df.drop_duplicates();                                      log.append(("Remove duplicates", len(df)))
df = apply_rule(df, df["ap_hi"].between(70, 250),            "Systolic (ap_hi) between 70 and 250")
df = apply_rule(df, df["ap_lo"].between(40, 150),            "Diastolic (ap_lo) between 40 and 150")
df = apply_rule(df, df["ap_hi"] > df["ap_lo"],               "Systolic > diastolic")
df = apply_rule(df, df["height"].between(120, 220),          "Height between 120 and 220 cm")
df = apply_rule(df, df["weight"].between(30, 200),           "Weight between 30 and 200 kg")
bmi_tmp = df["weight"] / (df["height"] / 100) ** 2
df = apply_rule(df, bmi_tmp.between(12, 60),                 "BMI between 12 and 60")

cleaning_log = pd.DataFrame(log, columns=["Step", "Rows left"])
cleaning_log["Rows removed"] = (-cleaning_log["Rows left"].diff()).fillna(0).astype(int)
print(f"Kept {len(df):,} of {len(df_raw):,} rows ({len(df) / len(df_raw):.1%}).")
print(cleaning_log)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].scatter(df_raw["ap_lo"], df_raw["ap_hi"], s=3, alpha=0.3, color="crimson")
axes[0].set_title("BEFORE cleaning: blood pressure")
axes[0].set_xlabel("ap_lo (diastolic)"); axes[0].set_ylabel("ap_hi (systolic)")
axes[1].scatter(df["ap_lo"], df["ap_hi"], s=3, alpha=0.15, color="seagreen")
axes[1].set_title("AFTER cleaning: blood pressure")
axes[1].set_xlabel("ap_lo (diastolic)"); axes[1].set_ylabel("ap_hi (systolic)")
plt.tight_layout(); plt.show()

# %% [markdown]
# Before cleaning, a few crazy points (up to 16,000) squeeze all real patients into one corner. After cleaning, we see the realistic cloud of blood pressures.
#
# **Small transformations:**
# - `age` → `age_years` (divide by 365.25, because of leap years).
# - `gender` (1/2) → `is_male` (0/1), which is easier to read and use.

# %%
df["age_years"] = (df["age"] / 365.25).round(1)
df["is_male"] = (df["gender"] == 2).astype(int)
df = df.drop(columns=["age", "gender"])
print("Age range:", df["age_years"].min(), "to", df["age_years"].max(), "years")
print("Women:", (df["is_male"] == 0).sum(), "| Men:", (df["is_male"] == 1).sum())

# %% [markdown]
# ## 3. Feature engineering (medical knowledge → new columns)
#
# **Feature engineering** = creating new, more informative columns from the existing ones. Here we use **medical knowledge**:
#
# | New feature | Formula | Medical meaning |
# |---|---|---|
# | `bmi` | weight / height² (m) | Body Mass Index: obesity is a major heart-disease risk |
# | `pulse_pressure` | ap_hi − ap_lo | high pulse pressure = stiff arteries |
# | `map` | (ap_hi + 2·ap_lo) / 3 | Mean Arterial Pressure: average pressure pushing blood into organs |
# | `bp_stage` | official AHA 2017 categories | 0 Normal, 1 Elevated, 2 Hypertension stage 1, 3 Hypertension stage 2 |
# | `bmi_class` | WHO categories | 0 Underweight, 1 Normal, 2 Overweight, 3 Obese |
# | `age_group` | 5-year bins | used for charts |
#
# **AHA blood-pressure stages** (American Heart Association, 2017):
# - Normal: systolic < 120 **and** diastolic < 80
# - Elevated: systolic 120–129 **and** diastolic < 80
# - Stage 1: systolic 130–139 **or** diastolic 80–89
# - Stage 2: systolic ≥ 140 **or** diastolic ≥ 90

# %%
df["bmi"] = (df["weight"] / (df["height"] / 100) ** 2).round(1)
df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
df["map"] = ((df["ap_hi"] + 2 * df["ap_lo"]) / 3).round(1)

def bp_stage(row):
    s, d = row["ap_hi"], row["ap_lo"]
    if s >= 140 or d >= 90:
        return 3   # Hypertension stage 2
    if s >= 130 or d >= 80:
        return 2   # Hypertension stage 1
    if s >= 120:
        return 1   # Elevated
    return 0       # Normal

df["bp_stage"] = df.apply(bp_stage, axis=1)
df["bmi_class"] = pd.cut(df["bmi"], [0, 18.5, 25, 30, 100], labels=[0, 1, 2, 3], right=False).astype(int)
df["age_group"] = pd.cut(df["age_years"], [29, 40, 45, 50, 55, 60, 66],
                         labels=["<40", "40-44", "45-49", "50-54", "55-59", "60-65"], right=False)

BP_NAMES = ["Normal", "Elevated", "Hypert. 1", "Hypert. 2"]
BMI_NAMES = ["Under", "Normal", "Over", "Obese"]
print(df.head())

# %% [markdown]
# ## 4. Exploratory Data Analysis (EDA)
#
# **EDA** = looking at the data with charts to find patterns **before** building models.
# For each factor, we ask: *"Is the disease more common when this factor is high?"*
#
# ### 4.1 Age

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.kdeplot(data=df, x="age_years", hue="cardio", fill=True, common_norm=False, ax=axes[0],
            palette={0: "#66c2a5", 1: "#fc8d62"})
axes[0].set_title("Age distribution: sick patients are older")
axes[0].set_xlabel("Age (years)")
rate = df.groupby("age_group", observed=True)["cardio"].mean() * 100
axes[1].bar(rate.index.astype(str), rate.values, color="#fc8d62")
for i, v in enumerate(rate.values):
    axes[1].text(i, v + 1, f"{v:.0f}%", ha="center")
axes[1].set_title("Disease rate by age group")
axes[1].set_ylabel("% with disease"); axes[1].set_ylim(0, 100)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Age is a strong factor:** the disease rate goes from about **1 in 4** patients under 40 to about **2 in 3** patients aged 60+.

# %% [markdown]
# ### 4.2 Blood pressure (the strongest factor)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
rate = df.groupby("bp_stage")["cardio"].mean() * 100
n = df["bp_stage"].value_counts().sort_index()
axes[0].bar(BP_NAMES, rate.values, color=["#66c2a5", "#ffd92f", "#fc8d62", "#e41a1c"])
for i, v in enumerate(rate.values):
    axes[0].text(i, v + 1, f"{v:.0f}%\n(n={n.iloc[i]:,})", ha="center", fontsize=9)
axes[0].set_title("Disease rate by blood-pressure stage (AHA)")
axes[0].set_ylabel("% with disease"); axes[0].set_ylim(0, 100)
sns.boxplot(data=df, x="cardio", y="ap_hi", ax=axes[1], palette=["#66c2a5", "#fc8d62"], showfliers=False)
axes[1].set_xticklabels(["No disease", "Disease"])
axes[1].set_title("Systolic blood pressure by group"); axes[1].set_xlabel("")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Blood pressure is the strongest factor:** only **22%** of patients with *normal* blood pressure are sick, against **78%** of patients in *hypertension stage 2*. That is 3.5 times more.

# %% [markdown]
# ### 4.3 Cholesterol, glucose and BMI

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
levels = ["Normal", "Above", "Well above"]
for ax, col, title in [(axes[0], "cholesterol", "Cholesterol"), (axes[1], "gluc", "Glucose")]:
    r = df.groupby(col)["cardio"].mean() * 100
    ax.bar(levels, r.values, color=["#66c2a5", "#ffd92f", "#e41a1c"])
    for i, v in enumerate(r.values):
        ax.text(i, v + 1, f"{v:.0f}%", ha="center")
    ax.set_title(f"Disease rate by {title}"); ax.set_ylim(0, 100); ax.set_ylabel("% with disease")
r = df.groupby("bmi_class")["cardio"].mean() * 100
axes[2].bar(BMI_NAMES, r.values, color=["#8da0cb", "#66c2a5", "#ffd92f", "#e41a1c"])
for i, v in enumerate(r.values):
    axes[2].text(i, v + 1, f"{v:.0f}%", ha="center")
axes[2].set_title("Disease rate by BMI class"); axes[2].set_ylim(0, 100)
plt.tight_layout(); plt.show()

# %% [markdown]
# The same "staircase" appears everywhere: the higher the cholesterol (44% → 60% → 76%), glucose (48% → 59% → 62%) or BMI (28% → 40% → 50% → 62%), the more disease.

# %% [markdown]
# ### 4.4 Lifestyle: smoking, alcohol, physical activity

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
rows = []
for col, name in [("smoke", "Smokes"), ("alco", "Alcohol"), ("active", "Active")]:
    for v in [0, 1]:
        rows.append({"Factor": name, "Value": "Yes" if v else "No",
                     "Rate": df.loc[df[col] == v, "cardio"].mean() * 100})
life = pd.DataFrame(rows)
sns.barplot(data=life, x="Factor", y="Rate", hue="Value", ax=ax, palette=["#b3b3b3", "#fc8d62"])
for c in ax.containers:
    ax.bar_label(c, fmt="%.1f%%")
ax.set_ylim(0, 70); ax.set_ylabel("% with disease")
ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
ax.set_title("Lifestyle factors: surprisingly small differences")
plt.show()

# %% [markdown]
# **Surprising result:** smokers and alcohol drinkers have a slightly **lower** disease rate in this dataset, which goes against medical knowledge.
#
# **Possible explanations (important for the discussion):**
# 1. These three columns are **self-reported**: patients may hide smoking or drinking.
# 2. **Confounding:** in this dataset most smokers are men and younger, and age matters more than smoking.
# 3. Patients who already know they are sick may have **stopped** smoking and drinking (*reverse causation*).
#
# The numbers below support explanation 2: **22% of men smoke against only 2% of women**, and smokers are about one year younger on average.
#
# ➡️ This is an example of **"correlation is not causation"**. Physical activity behaves as expected: active people have less disease.

# %%
print("Share of smokers among men:  ", f"{df.loc[df.is_male == 1, 'smoke'].mean():.1%}")
print("Share of smokers among women:", f"{df.loc[df.is_male == 0, 'smoke'].mean():.1%}")
print("Average age of smokers:      ", round(df.loc[df.smoke == 1, "age_years"].mean(), 1))
print("Average age of non-smokers:  ", round(df.loc[df.smoke == 0, "age_years"].mean(), 1))

# %% [markdown]
# ### 4.5 Correlation heatmap
# **Correlation** measures how much two columns move together (from −1 to +1). We look especially at the last row: correlation with `cardio`.

# %%
num_cols = ["age_years", "is_male", "height", "weight", "bmi", "ap_hi", "ap_lo", "pulse_pressure", "map",
            "bp_stage", "cholesterol", "gluc", "smoke", "alco", "active", "cardio"]
corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 7},
            mask=np.triu(np.ones_like(corr, dtype=bool), k=1))
ax.set_title("Correlation matrix")
plt.show()

# %%
print(corr["cardio"].drop("cardio").sort_values(key=abs, ascending=False).round(3).to_frame("correlation with cardio"))

# %% [markdown]
# **Observations:**
# - The blood-pressure family (`ap_hi`, `map`, `ap_lo`, `bp_stage`, `pulse_pressure`) is **by far** the most correlated with disease.
# - Then come **age**, **cholesterol**, **weight / BMI**.
# - Some features are strongly correlated **with each other** (e.g. `ap_hi`, `map` and `bp_stage`). This is called **multicollinearity**. Tree models are not affected by it; for logistic regression we use **regularization**, which handles it.

# %% [markdown]
# ## 5. Statistical tests: are the differences real or just luck?
#
# Charts show differences, but are they **statistically significant**?
# - **Numeric features** (age, blood pressure, BMI…): **Mann-Whitney U test**. It compares the two groups (sick vs not sick) and does **not** assume a normal distribution.
# - **Categorical features** (cholesterol, smoking…): **Chi-square (χ²) test of independence**.
#
# **Null hypothesis H₀:** the feature has **no** relationship with the disease. If **p-value < 0.05**, we reject H₀.
#
# ⚠️ **Important subtlety:** with ~68,000 patients, even tiny differences become "significant". So we also measure the **effect size** (how *big* the difference is):
# - **Cohen's d** for numeric features (0.2 small, 0.5 medium, 0.8 large)
# - **Cramér's V** for categorical features (0.1 small, 0.3 medium, 0.5 large)

# %%
def cohens_d(a, b):
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / pooled

def cramers_v(table):
    chi2 = stats.chi2_contingency(table)[0]
    n = table.values.sum()
    return np.sqrt(chi2 / (n * (min(table.shape) - 1)))

sick, healthy = df[df.cardio == 1], df[df.cardio == 0]
results = []
for col in ["age_years", "ap_hi", "ap_lo", "map", "pulse_pressure", "bmi", "weight", "height"]:
    p = stats.mannwhitneyu(sick[col], healthy[col]).pvalue
    results.append([col, "Mann-Whitney U", p, cohens_d(sick[col], healthy[col]), "Cohen's d"])
for col in ["bp_stage", "cholesterol", "gluc", "bmi_class", "is_male", "smoke", "alco", "active"]:
    table = pd.crosstab(df[col], df["cardio"])
    p = stats.chi2_contingency(table)[1]
    results.append([col, "Chi-square", p, cramers_v(table), "Cramér's V"])

tests = pd.DataFrame(results, columns=["Feature", "Test", "p-value", "Effect size", "Effect measure"])
tests["Significant (p<0.05)"] = np.where(tests["p-value"] < 0.05, "Yes", "No")
tests["p-value"] = tests["p-value"].apply(lambda p: "< 1e-300" if p == 0 else f"{p:.1e}")
tests["Effect size"] = tests["Effect size"].round(3)
print(tests.sort_values("Effect size", key=abs, ascending=False).reset_index(drop=True))

# %% [markdown]
# **Conclusion of the statistical tests:**
# - Blood pressure has a **large** effect, age and cholesterol a **medium/small** effect.
# - Smoking and alcohol are statistically significant (p < 0.05) but their effect size is **tiny** (Cramér's V < 0.02): they will carry very little predictive power.
# - Gender is **not** significant (p = 0.06): men and women have almost the same disease rate in this dataset.
# - This shows why effect size matters: with big data, *"significant"* does not mean *"important"*.

# %% [markdown]
# ### Save the clean dataset

# %%
df.to_csv("cardio_clean.csv", index=False)
print("Saved cardio_clean.csv:", df.shape)

# %% [markdown]
# ## 6. Modelling: comparing 7 different models
#
# ### 6.1 Choose the features (X) and the target (y)
# - **X** = the information we give to the model (the "question").
# - **y** = what the model must predict (the "answer"): `cardio`.
#
# We drop `age_group`, which was only used for charts (it repeats `age_years`).

# %%
import time
from sklearn.model_selection import (train_test_split, StratifiedKFold, cross_validate,
                                     cross_val_predict, RandomizedSearchCV, learning_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier,
                              StackingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve, brier_score_loss,
                             precision_recall_curve, classification_report)

ORIGINAL_FEATURES = ["age_years", "is_male", "height", "weight", "ap_hi", "ap_lo",
                     "cholesterol", "gluc", "smoke", "alco", "active"]
ENGINEERED_FEATURES = ["bmi", "pulse_pressure", "map", "bp_stage", "bmi_class"]
FEATURES = ORIGINAL_FEATURES + ENGINEERED_FEATURES

X = df[FEATURES].astype(float)   # all numbers as decimals (some tools require it)
y = df["cardio"]
print("X shape:", X.shape, "| y shape:", y.shape)

# %% [markdown]
# ### 6.2 Train / test split (80% / 20%)
#
# We **lock 20% of the patients in a safe** (the **test set**) and do not touch them until the very end.
# This simulates **new patients** the model has never seen, which is the only honest way to measure performance.
#
# - `stratify=y` keeps the same 50/50 balance in both parts.
# - `random_state=42` makes the split reproducible.

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print(f"Train: {X_train.shape[0]:,} patients | Test: {X_test.shape[0]:,} patients")
print(f"Disease rate → train: {y_train.mean():.1%} | test: {y_test.mean():.1%}")

# %% [markdown]
# ### 6.3 The 7 models (in simple words)
#
# | Model | Idea in one sentence |
# |---|---|
# | **Logistic Regression** | gives each feature a weight, adds them up and turns the sum into a probability |
# | **Naive Bayes** | uses probabilities, assuming the features are independent of each other |
# | **K-Nearest Neighbors (KNN)** | looks at the 50 most similar patients and takes a vote |
# | **Decision Tree** | asks a series of yes/no questions ("is ap_hi > 129?") |
# | **Random Forest** | 200 different decision trees vote together (*bagging*) |
# | **Gradient Boosting (HistGradientBoosting)** | trees built one after another, each one correcting the mistakes of the previous ones (*boosting*). Same algorithm family as LightGBM / XGBoost |
# | **Neural Network (MLP)** | layers of artificial neurons that learn non-linear patterns |
#
# **Scaling:** Logistic Regression, KNN and the Neural Network are sensitive to the *scale* of numbers (height ~165 vs smoke 0/1),
# so we put a `StandardScaler` before them inside a **Pipeline**. The pipeline makes sure the scaler only learns from the training part, so there is **no data leakage**.

# %%
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Naive Bayes": GaussianNB(),
    "KNN (k=50)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=50)),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                            n_jobs=-1, random_state=RANDOM_STATE),
    "Gradient Boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    "Neural Network (MLP)": make_pipeline(StandardScaler(),
                                          MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                                        max_iter=200, random_state=RANDOM_STATE)),
}

# %% [markdown]
# ### 6.4 5-fold cross-validation
#
# Instead of judging a model on a single split (which could be lucky or unlucky), we use **5-fold cross-validation**:
# the training set is cut into 5 parts; the model trains on 4 parts and is tested on the 5th, **5 times**, each time with a different part.
# We report the **average** and the **standard deviation** (how stable the model is).
#
# **Metrics:**
# - **Accuracy**: % of correct predictions.
# - **Precision**: when the model says "sick", how often is it right?
# - **Recall (sensitivity)**: of all truly sick patients, how many did we catch? ← **most important in medicine**
# - **F1**: balance between precision and recall.
# - **ROC-AUC**: how well the model *ranks* sick patients above healthy ones (0.5 = random, 1 = perfect).

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

rows = []
for name, model in models.items():
    start = time.time()
    s = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    rows.append({"Model": name,
                 **{m.capitalize() if m != "roc_auc" else "ROC-AUC": s[f"test_{m}"].mean() for m in scoring},
                 "AUC std": s["test_roc_auc"].std(),
                 "Time (s)": time.time() - start})
    print(f"{name:<22} done in {time.time() - start:5.1f}s")

baseline = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
print(baseline.round(4))

# %%
fig, ax = plt.subplots(figsize=(10, 4))
b = baseline.sort_values("ROC-AUC")
ax.barh(b["Model"], b["ROC-AUC"], xerr=b["AUC std"], color="#8da0cb")
for i, v in enumerate(b["ROC-AUC"]):
    ax.text(v + 0.002, i, f"{v:.4f}", va="center")
ax.set_xlim(0.65, 0.82)
ax.set_title("Baseline models: ROC-AUC (5-fold cross-validation)")
ax.set_xlabel("ROC-AUC (higher is better)")
plt.show()

# %% [markdown]
# **Observations:**
# - The **tree ensembles** (Gradient Boosting, Random Forest) and the **Neural Network** are on top, with Logistic Regression very close behind.
# - **Naive Bayes** is last: its assumption "features are independent" is false here (ap_hi, ap_lo, map and bp_stage are strongly linked).
# - The very small standard deviations show the results are **stable**: they do not depend on luck.
# - All the good models are packed together around the same score. This is a first hint that the **data itself has a ceiling** (see section 9.4).

# %% [markdown]
# ### 6.5 Did our feature engineering help? (ablation study)
# An **ablation study** removes something to measure its effect. We train the same Gradient Boosting and Logistic Regression **with and without** the new medical features.

# %%
abl = []
for feats, label in [(ORIGINAL_FEATURES, "Original 11 features"), (FEATURES, "Original + 5 engineered")]:
    for name in ["Logistic Regression", "Gradient Boosting"]:
        s = cross_validate(models[name], X_train[feats], y_train, cv=cv, scoring=["accuracy", "roc_auc"])
        abl.append({"Features": label, "Model": name,
                    "Accuracy": s["test_accuracy"].mean(), "ROC-AUC": s["test_roc_auc"].mean()})
print(pd.DataFrame(abl).pivot(index="Model", columns="Features", values=["Accuracy", "ROC-AUC"]).round(4))

# %% [markdown]
# **Result (an honest one):** the engineered features give **no real gain in accuracy** (differences of about 0.001).
#
# **Why?** All five new features are calculated from columns the model already has (`ap_hi`, `ap_lo`, `height`, `weight`).
# Gradient Boosting can rebuild these combinations by itself with its trees, and for Logistic Regression `map` and `pulse_pressure`
# are straight-line combinations of `ap_hi` and `ap_lo`, so they add nothing new.
#
# **So why keep them?** Because they make the model **much easier to explain to doctors**: "hypertension stage 2" and "BMI 35"
# are words doctors use every day, while "ap_hi × ap_lo interaction" is not. Knowing *when* a technique does not help is also a result.

# %% [markdown]
# ## 7. Hyper-parameter tuning and stacking
#
# ### 7.1 What is a hyper-parameter?
# A **hyper-parameter** is a setting we choose **before** training: the number of trees, the depth of each tree, the learning speed…
# A bit like the temperature and time of an oven: the recipe (the data) is the same, but the settings change the result.
#
# ### 7.2 Randomized search
# We test **random combinations** of settings (20 for Gradient Boosting, 10 for Random Forest, all 5 for Logistic Regression). Each combination is judged with 3-fold cross-validation, using ROC-AUC.
# This is smarter than testing *every* combination (*grid search*), which would take hours, and in practice it finds settings just as good.

# %%
search_spaces = {
    "Gradient Boosting": (HistGradientBoostingClassifier(random_state=RANDOM_STATE), {
        "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
        "max_iter": [200, 300, 500],
        "max_leaf_nodes": [15, 31, 63],
        "max_depth": [None, 4, 6, 8],
        "min_samples_leaf": [20, 50, 100, 200],
        "l2_regularization": [0.0, 0.1, 1.0, 5.0],
    }),
    "Random Forest": (RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE), {
        "n_estimators": [150],
        "max_depth": [8, 10, 12, 14],
        "min_samples_leaf": [5, 10, 20, 40],
        "max_features": ["sqrt", 0.5],
    }),
    "Logistic Regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), {
        "logisticregression__C": [0.001, 0.01, 0.1, 1, 10],
    }),
}

tuned, tune_rows = {}, []
cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
for name, (estimator, grid) in search_spaces.items():
    start = time.time()
    n_iter = min(20 if name == "Gradient Boosting" else 10, int(np.prod([len(v) for v in grid.values()])))
    search = RandomizedSearchCV(estimator, grid, n_iter=n_iter, scoring="roc_auc", cv=cv3,
                                random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X_train, y_train)
    tuned[name] = search.best_estimator_
    before = baseline.loc[baseline.Model == name, "ROC-AUC"].values[0]
    tune_rows.append({"Model": name, "AUC before": before, "AUC after tuning": search.best_score_,
                      "Best settings": search.best_params_, "Time (s)": round(time.time() - start)})
pd.set_option("display.max_colwidth", 200)
print(pd.DataFrame(tune_rows).round(4))

# %% [markdown]
# **Observation:** tuning improves the ROC-AUC only slightly (+0.0004 for Gradient Boosting). The default settings were already good,
# and, as the learning curve in section 9.2 confirms, the limit comes from the **data**, not from the model settings.
# The best Gradient Boosting prefers **simple trees** (max 15 leaves, at least 200 patients per leaf, strong regularization): noisy data rewards simple models.

# %% [markdown]
# ### 7.3 Stacking: a "committee of experts"
# **Stacking** combines several different models. Each base model gives its probability, and a final **meta-model** (a logistic regression)
# learns how much to trust each one. Different models make **different mistakes**, so together they can do better than alone.
#
# Our committee: tuned Gradient Boosting + Neural Network + tuned Logistic Regression: three *very different* kinds of model (trees, neurons, linear).
# (Random Forest is left out of the committee because it is very similar to Gradient Boosting and much slower to train.)

# %%
stack = StackingClassifier(
    estimators=[("gb", tuned["Gradient Boosting"]),
                ("mlp", models["Neural Network (MLP)"]),
                ("lr", tuned["Logistic Regression"])],
    final_estimator=LogisticRegression(), cv=3, stack_method="predict_proba", n_jobs=1)

final_candidates = {
    "Tuned Logistic Regression": tuned["Logistic Regression"],
    "Tuned Random Forest": tuned["Random Forest"],
    "Tuned Gradient Boosting": tuned["Gradient Boosting"],
    "Stacking ensemble": stack,
}
oof_proba, cand_rows = {}, []
for name, model in final_candidates.items():
    start = time.time()
    # out-of-fold probabilities: every training patient is predicted by a model that did NOT see it
    p = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    oof_proba[name] = p
    cand_rows.append({"Model": name, "Accuracy": accuracy_score(y_train, p >= 0.5),
                      "ROC-AUC": roc_auc_score(y_train, p), "Recall": recall_score(y_train, p >= 0.5),
                      "Precision": precision_score(y_train, p >= 0.5), "Time (s)": round(time.time() - start)})
candidates = pd.DataFrame(cand_rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
print(candidates.round(4))

# %% [markdown]
# ### 7.4 Choosing the final model: Occam's razor
# The stacking ensemble and the tuned Gradient Boosting are practically **tied** (difference ≈ 0.0001 AUC), and stacking takes about 13× longer to train.
#
# **Rule (Occam's razor):** among the models within **0.001 AUC** of the best one, we choose the **simplest**.
# A simpler model is faster, easier to explain to a doctor, and less likely to break on new data.
# (We still have **not** touched the test set.)

# %%
simplicity_order = ["Tuned Logistic Regression", "Tuned Gradient Boosting", "Tuned Random Forest", "Stacking ensemble"]
best_auc = candidates["ROC-AUC"].max()
auc_of = dict(zip(candidates["Model"], candidates["ROC-AUC"]))
best_name = next(m for m in simplicity_order if auc_of[m] >= best_auc - 0.001)
best_model = final_candidates[best_name]
print(f"Best AUC: {best_auc:.4f} | Final model (simplest within 0.001): {best_name} ({auc_of[best_name]:.4f})")

# %% [markdown]
# ## 8. Thinking like a doctor: decision threshold and calibration
#
# ### 8.1 Not all mistakes are equal
# The model outputs a **probability** (e.g. 0.63 = 63% risk). By default we say "sick" when the probability is ≥ 0.5. But:
# - **False Negative** (sick patient told "you are fine") → the disease is missed and can lead to a heart attack. **Very costly.**
# - **False Positive** (healthy patient told "maybe sick") → an extra check-up. **Less costly.**
#
# For a **screening tool**, we prefer to **catch more sick patients** (higher recall), even if we create a few more false alarms.
# We therefore **lower the threshold** until the model catches **at least 80% of sick patients**.
#
# ⚠️ We choose this threshold with the **out-of-fold training predictions**, never with the test set (otherwise we would be cheating).

# %%
p_oof = oof_proba[best_name]
prec, rec, thr = precision_recall_curve(y_train, p_oof)
TARGET_RECALL = 0.80
idx = np.where(rec[:-1] >= TARGET_RECALL)[0][-1]   # highest threshold that still gives recall ≥ 80%
THRESHOLD = float(thr[idx])

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(thr, prec[:-1], label="Precision", color="#8da0cb")
ax.plot(thr, rec[:-1], label="Recall", color="#fc8d62")
ax.axvline(0.5, ls=":", color="grey", label="Default threshold 0.5")
ax.axvline(THRESHOLD, ls="--", color="crimson", label=f"Medical threshold {THRESHOLD:.2f}")
ax.set_xlabel("Decision threshold"); ax.set_ylabel("Score"); ax.set_xlim(0.1, 0.9)
ax.set_title("Precision / recall trade-off: lowering the threshold catches more sick patients")
ax.legend(); plt.show()

for t, label in [(0.5, "Default 0.50"), (THRESHOLD, f"Medical {THRESHOLD:.2f}")]:
    pred = p_oof >= t
    print(f"{label}: recall = {recall_score(y_train, pred):.1%}, precision = {precision_score(y_train, pred):.1%}, "
          f"accuracy = {accuracy_score(y_train, pred):.1%}")

# %% [markdown]
# ### 8.2 Calibration: can we trust the probabilities?
# A model is **well calibrated** if, among all patients it gives "70% risk", about **70% are really sick**.
# This matters because a doctor will read the probability as a real risk.
# The **Brier score** measures the error of probabilities (0 = perfect, lower is better).

# %%
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot([0, 1], [0, 1], "k:", label="Perfect calibration")
for name in candidates["Model"]:
    frac, mean_pred = calibration_curve(y_train, oof_proba[name], n_bins=10)
    ax.plot(mean_pred, frac, marker="o", ms=4,
            label=f"{name} (Brier {brier_score_loss(y_train, oof_proba[name]):.4f})")
ax.set_xlabel("Predicted probability"); ax.set_ylabel("Real fraction of sick patients")
ax.set_title("Calibration curves"); ax.legend(fontsize=8); plt.show()

# %% [markdown]
# The curves follow the diagonal closely → the predicted probabilities are **reliable** and can be shown to a doctor as a risk percentage.

# %% [markdown]
# ## 9. Final evaluation on the test set (never seen before)
#
# Now we open the safe. We train the final model on **all** the training data and evaluate it **once** on the 20% test patients.

# %%
best_model.fit(X_train, y_train)
p_test = best_model.predict_proba(X_test)[:, 1]

def summary(y_true, proba, t):
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"Accuracy": accuracy_score(y_true, pred), "Precision": precision_score(y_true, pred),
            "Recall (sensitivity)": recall_score(y_true, pred), "Specificity": tn / (tn + fp),
            "F1": f1_score(y_true, pred), "ROC-AUC": roc_auc_score(y_true, proba),
            "Missed sick patients (FN)": fn, "False alarms (FP)": fp}

final_results = pd.DataFrame({"Threshold 0.50": summary(y_test, p_test, 0.5),
                              f"Medical threshold {THRESHOLD:.2f}": summary(y_test, p_test, THRESHOLD)})
print(final_results.map(lambda v: f"{v:,.0f}" if v > 1 else f"{v:.4f}"))

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, t, title in [(axes[0], 0.5, "Threshold 0.50"), (axes[1], THRESHOLD, f"Medical threshold {THRESHOLD:.2f}")]:
    ConfusionMatrixDisplay(confusion_matrix(y_test, p_test >= t),
                           display_labels=["Healthy", "Sick"]).plot(ax=ax, cmap="Blues", colorbar=False, values_format=",")
    ax.set_title(title); ax.grid(False)
fpr, tpr, _ = roc_curve(y_test, p_test)
axes[2].plot(fpr, tpr, color="crimson", label=f"{best_name} (AUC = {roc_auc_score(y_test, p_test):.3f})")
axes[2].plot([0, 1], [0, 1], "k:", label="Random guess (AUC = 0.5)")
axes[2].set_xlabel("False positive rate"); axes[2].set_ylabel("True positive rate (recall)")
axes[2].set_title("ROC curve on the test set"); axes[2].legend(loc="lower right")
plt.tight_layout(); plt.show()

# %%
print(classification_report(y_test, p_test >= 0.5, target_names=["Healthy", "Sick"], digits=3))

# %% [markdown]
# ### 9.1 Is the model overfitting?
# **Overfitting** = the model memorises the training data instead of learning general rules (like a student who memorises answers).
# We compare the score on the training data with the score on the test data: if they are close, there is no overfitting.

# %%
p_train_fit = best_model.predict_proba(X_train)[:, 1]
print(pd.DataFrame({"Train": [accuracy_score(y_train, p_train_fit >= 0.5), roc_auc_score(y_train, p_train_fit)],
              "Cross-validation": [candidates.set_index("Model").loc[best_name, "Accuracy"], auc_of[best_name]],
              "Test": [accuracy_score(y_test, p_test >= 0.5), roc_auc_score(y_test, p_test)]},
             index=["Accuracy", "ROC-AUC"]).round(4))

# %% [markdown]
# ### 9.2 Learning curve: would more data help?

# %%
sizes, tr_scores, val_scores = learning_curve(
    tuned["Gradient Boosting"], X_train, y_train, cv=cv3, scoring="roc_auc",
    train_sizes=[0.05, 0.1, 0.2, 0.4, 0.7, 1.0], n_jobs=1)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(sizes, tr_scores.mean(1), "o-", label="Training score")
ax.plot(sizes, val_scores.mean(1), "o-", label="Validation score")
ax.set_xlabel("Number of training patients"); ax.set_ylabel("ROC-AUC")
ax.set_title("Learning curve (tuned Gradient Boosting)"); ax.legend(); plt.show()

# %% [markdown]
# The validation curve becomes **flat** after about 15,000 patients: adding more patients of the same kind would barely help.
# To do better, we would need **new types of information** (better features), not more rows.

# %% [markdown]
# ### 9.3 Error analysis: where does the model make mistakes?

# %%
test_view = X_test.copy()
test_view["true"] = y_test.values
test_view["proba"] = p_test
test_view["error"] = np.where((p_test >= 0.5) != y_test.values, "Wrong", "Correct")
err = test_view.groupby("bp_stage").apply(lambda g: pd.Series({
    "Patients": len(g), "Accuracy": (g["error"] == "Correct").mean()}), include_groups=False)
err.index = BP_NAMES
err["Patients"] = err["Patients"].astype(int)
print(err.round(3))

# %% [markdown]
# The model is very good for clear cases (very high blood pressure) and struggles most in the middle stages (**Hypertension stage 1**),
# where sick and healthy patients look very similar on paper.

# %% [markdown]
# ### 9.4 Why can't we reach 90% accuracy? The dataset has a ceiling
# Many students are disappointed by ~73% accuracy. Let's **prove** that this is a limit of the data and not of our model.
# We look for patients with **exactly the same values on every feature**. If identical patients have **different** answers,
# no model in the world can classify all of them correctly.

# %%
key = ORIGINAL_FEATURES
groups = df.groupby(key)["cardio"].agg(["count", "mean"])
groups = groups[groups["count"] > 1]
conflict = groups[(groups["mean"] > 0) & (groups["mean"] < 1)]
n_in_groups = groups["count"].sum()
n_conflict = conflict["count"].sum()
print(f"Patients who have at least one 'identical twin' in the data: {n_in_groups:,}")
print(f"... of which belong to a group with CONTRADICTORY labels: {n_conflict:,} ({n_conflict / n_in_groups:.0%})")

# Even simpler: patients with the most common "textbook" profile
common = df.groupby(["ap_hi", "ap_lo", "cholesterol", "gluc"])["cardio"].agg(["count", "mean"]) \
           .sort_values("count", ascending=False).head(5)
common.columns = ["Number of patients", "Disease rate"]
print(common.round(3))

# %% [markdown]
# **Key insight:** thousands of patients share the same measurements but have **different diagnoses**.
# For example, about **18,700 patients** have blood pressure 120/80 with normal cholesterol and normal glucose, and **32%** of them are sick anyway.
# Among patients who have an exact "twin" (same values on all 11 original features), almost **half** belong to a group with contradictory diagnoses.
#
# **Why?** The dataset does not contain the information that would separate them: **ECG, family history, LDL/HDL cholesterol values,
# medication, troponin…** Also, smoking, alcohol and activity are self-reported.
#
# ➡️ The ~73% accuracy is **close to the best possible on this data**. Published studies on this same dataset report about **72–74%** accuracy.
# Getting much more would be a warning sign of **data leakage** (cheating by mistake), not a success.

# %% [markdown]
# ## 10. Explainability: why does the model decide what it decides?
#
# A doctor will never trust a "black box". We explain the model at 3 levels:
# 1. **Global**: which features matter most overall? → *Permutation importance*
# 2. **Shape**: how does risk change when a feature goes up? → *Partial dependence plots*
# 3. **Individual**: why *this* patient? → *Shapley values* (the idea behind SHAP)
#
# ### 10.1 Permutation importance
# **Idea:** take one column and **shuffle it randomly**, which destroys its information. If the model's score drops a lot, that column was important.
# It is like removing one ingredient from a recipe to see how much the taste changes.

# %%
perm = permutation_importance(best_model, X_test, y_test, scoring="roc_auc", n_repeats=5,
                              random_state=RANDOM_STATE, n_jobs=1)
imp = pd.Series(perm.importances_mean, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(imp.index, imp.values, xerr=perm.importances_std[np.argsort(perm.importances_mean)], color="#66c2a5")
ax.set_title("Permutation importance (drop in ROC-AUC when the feature is shuffled)")
ax.set_xlabel("Drop in ROC-AUC")
plt.show()

# %% [markdown]
# **Systolic blood pressure (`ap_hi`)** is by far the most important feature, followed by **age** and **cholesterol**.
#
# ⚠️ **Note on correlated features:** `ap_hi`, `ap_lo`, `map`, `pulse_pressure` and `bp_stage` carry overlapping information.
# When one of them is shuffled, the model can partly "lean" on the others, so the importance of the blood-pressure *family* is shared between them.
# Together, blood pressure is even more dominant than this chart suggests.

# %% [markdown]
# ### 10.2 Partial dependence: how does risk change?
# These plots show the **average predicted risk** when we change one feature and keep everything else the same.

# %%
fig, ax = plt.subplots(figsize=(15, 3.8))
PartialDependenceDisplay.from_estimator(tuned["Gradient Boosting"], X_train.sample(3000, random_state=RANDOM_STATE),
                                        ["ap_hi", "age_years", "cholesterol", "bmi"], ax=ax,
                                        n_cols=4, grid_resolution=30, response_method="predict_proba", method="brute")
fig.suptitle("Partial dependence (tuned Gradient Boosting): predicted risk vs feature value", y=1.03)
plt.tight_layout(); plt.show()

# %% [markdown]
# - **Blood pressure:** the average risk stays around **35–40% below 130 mmHg**, then **jumps to about 75% between 130 and 140**. These are exactly the AHA cut-offs for hypertension stage 1 (130) and stage 2 (140). The model rediscovered medical knowledge on its own!
# - **Age:** risk climbs steadily, from about 39% at age 41 to about 65% at age 63.
# - **Cholesterol:** about 47% → 53% → 71% across the three levels; "well above normal" is the big step.
# - **BMI:** risk increases slowly and gently with weight (from about 47% to 53%).

# %% [markdown]
# ### 10.3 Shapley values (the idea behind SHAP), coded from scratch
#
# **Shapley values** come from **game theory** (Lloyd Shapley, Nobel Prize in Economics 2012).
# Imagine the features are players in a team, and the "prize" is the patient's predicted risk.
# The Shapley value of a feature is its **fair share of the prize**: how much it pushed the risk **up (+)** or **down (−)** compared with an average patient.
#
# **How we compute it (Monte-Carlo permutation method, the same idea as the SHAP library's `PermutationExplainer`):**
# 1. Start from a random "average" patient taken from the training data.
# 2. Add the real patient's feature values **one by one, in a random order**.
# 3. Each time a feature is added, record how much the predicted risk changes. That change is the feature's contribution.
# 4. Repeat with many random orders and average the results.
#
# **Nice property:** for each patient, *average risk + sum of Shapley values = this patient's predicted risk*. Nothing is lost.

# %%
def shapley_values(model, x_row, background, n_perm=60, rng=None):
    """Monte-Carlo Shapley values for ONE patient (x_row: 1-D array), one value per feature."""
    rng = rng or np.random.default_rng(RANDOM_STATE)
    p = len(x_row)
    rows, plan = [], []
    for _ in range(n_perm):
        order = rng.permutation(p)
        z = background[rng.integers(len(background))].copy()   # start from a random real patient
        rows.append(z.copy())
        for j in order:                                          # switch features one by one to x's values
            z[j] = x_row[j]
            rows.append(z.copy())
        plan.append(order)
    preds = model.predict_proba(pd.DataFrame(np.array(rows), columns=FEATURES))[:, 1]
    phi = np.zeros(p)
    for k, order in enumerate(plan):
        chain = preds[k * (p + 1):(k + 1) * (p + 1)]
        phi[order] += np.diff(chain)                             # marginal contribution of each feature
    return phi / n_perm

background = X_train.sample(500, random_state=RANDOM_STATE).values.astype(float)
explain_model = best_model   # the final model (tuned Gradient Boosting): fast to evaluate
base_rate = explain_model.predict_proba(X_train.sample(5000, random_state=1))[:, 1].mean()

sample = X_test.sample(300, random_state=RANDOM_STATE)
rng = np.random.default_rng(RANDOM_STATE)
start = time.time()
SHAP = np.array([shapley_values(explain_model, r.astype(float), background, rng=rng) for r in sample.values])
print(f"Computed Shapley values for {len(sample)} patients x {len(FEATURES)} features in {time.time() - start:.0f}s")

# check the "nothing is lost" property
pred_sample = explain_model.predict_proba(sample)[:, 1]
print("Check: mean |(base + sum of Shapley) − prediction| =",
      round(np.abs(base_rate + SHAP.sum(1) - pred_sample).mean(), 3),
      "(small → correct; the tiny gap is Monte-Carlo noise from using random orders)")

# %%
# Global summary ("beeswarm" style): each dot is one patient
order = np.argsort(np.abs(SHAP).mean(0))
fig, ax = plt.subplots(figsize=(9, 7))
for i, j in enumerate(order):
    vals = sample.iloc[:, j].values.astype(float)
    colors = (vals - vals.min()) / (vals.max() - vals.min() + 1e-9)
    jitter = np.random.default_rng(j).normal(0, 0.08, len(vals))
    sc = ax.scatter(SHAP[:, j], i + jitter, c=colors, cmap="coolwarm", s=8, alpha=0.8)
ax.set_yticks(range(len(order))); ax.set_yticklabels(np.array(FEATURES)[order])
ax.axvline(0, color="grey", lw=0.8)
ax.set_xlabel("Shapley value (impact on predicted risk)")
ax.set_title("Shapley summary: red = high feature value, blue = low feature value")
cb = plt.colorbar(sc, ax=ax); cb.set_label("Feature value (low → high)")
plt.show()

# %% [markdown]
# **How to read it:** each dot is a patient. Dots on the **right** = this feature **increased** the risk; on the **left** = **decreased** it.
# - High `ap_hi` (red) → strongly to the right: high blood pressure pushes risk up a lot.
# - High age (red) → right; young age (blue) → left.
# - High cholesterol (red) → right.
# - Physical activity (red = active) → slightly left: being active lowers risk.
#
# **Surprise again:** high glucose, smoking and alcohol (red dots) sit slightly on the **left**. The model gives them a small *negative* effect.
# - For **glucose**: high glucose almost always comes with high cholesterol (they are correlated). Once the model has already counted cholesterol, the remaining effect of glucose is small and slightly negative. This is a statistical effect, not medicine.
# - For **smoking and alcohol**: these are the self-reporting and confounding problems we found in section 4.4.
#
# ➡️ The model is only as good as its data: explainability helps us **detect** these data problems instead of hiding them.

# %% [markdown]
# ### 10.4 Explaining individual patients

# %%
def explain_patient(i, title):
    phi = SHAP[i]
    idx_sorted = np.argsort(np.abs(phi))[::-1][:8]
    vals = sample.iloc[i]
    labels = [f"{FEATURES[j]} = {vals.iloc[j]:g}" for j in idx_sorted][::-1]
    contrib = phi[idx_sorted][::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(labels, contrib, color=["#e41a1c" if c > 0 else "#4daf4a" for c in contrib])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_title(f"{title}: average risk {base_rate:.0%} → predicted risk {pred_sample[i]:.0%}")
    ax.set_xlabel("Contribution to risk (red = increases, green = decreases)")
    plt.show()

high = int(np.argmax(pred_sample)); low = int(np.argmin(pred_sample))
explain_patient(high, "High-risk patient")
explain_patient(low, "Low-risk patient")

# %% [markdown]
# Now the doctor sees **why**: e.g. *"risk is high mainly because blood pressure is 170 and cholesterol is well above normal"*.
# This is what makes an AI model **trustworthy and usable** in a hospital.

# %% [markdown]
# ## 11. Fairness check: does the model work equally well for women and men?
#
# An AI used in medicine must not be worse for one group of patients. We compare the performance for **women and men** on the test set,
# and also across **age groups**.

# %%
def group_metrics(mask):
    yt, pr = y_test[mask], p_test[mask]
    pred = pr >= THRESHOLD
    tn, fp, fn, tp = confusion_matrix(yt, pred).ravel()
    return {"Patients": int(mask.sum()), "Disease rate": yt.mean(), "Accuracy@0.5": accuracy_score(yt, pr >= 0.5),
            "ROC-AUC": roc_auc_score(yt, pr), "Recall (medical thr.)": tp / (tp + fn),
            "False-alarm rate (medical thr.)": fp / (fp + tn)}

fair = pd.DataFrame({"Women": group_metrics(X_test["is_male"] == 0),
                     "Men": group_metrics(X_test["is_male"] == 1)}).T
fair["Patients"] = fair["Patients"].astype(int)
print(fair.round(3))

# %%
age_bins = pd.cut(X_test["age_years"], [29, 45, 55, 66], labels=["< 45", "45-54", "55+"], right=False)
fair_age = pd.DataFrame({g: group_metrics(age_bins == g) for g in ["< 45", "45-54", "55+"]}).T
fair_age["Patients"] = fair_age["Patients"].astype(int)
print(fair_age.round(3))

# %% [markdown]
# **Gender:** the model performs **almost identically** for women and men (differences of about 1 point or less) → no gender bias.
#
# **Age: here we found a real issue.** With one single threshold for everybody:
# - **Young patients (< 45):** the model catches only about **61%** of the sick ones. It "thinks" young people are rarely sick, so it misses some.
# - **Older patients (55+):** it catches about **89%** of the sick ones, but raises a false alarm for about **2 out of 3** healthy patients.
#
# **Why?** Age is one of the strongest features, so the model's probabilities are pushed down for the young and up for the old.
#
# **Possible fix (future work):** use **age-specific thresholds** (lower for young patients, higher for older ones), or train with a fairness constraint.
# Reporting this honestly is exactly what a responsible AI study should do.

# %% [markdown]
# ## 12. Heart-risk calculator
# A simple function that takes a new patient's exam results and returns the **risk**, the **decision**, and the **top reasons**.
# This shows how the model could be used in a real clinic.

# %%
def heart_risk(age, is_male, height, weight, ap_hi, ap_lo, cholesterol=1, gluc=1, smoke=0, alco=0, active=1):
    p = pd.DataFrame([dict(age_years=age, is_male=is_male, height=height, weight=weight, ap_hi=ap_hi, ap_lo=ap_lo,
                           cholesterol=cholesterol, gluc=gluc, smoke=smoke, alco=alco, active=active)])
    p["bmi"] = p["weight"] / (p["height"] / 100) ** 2
    p["pulse_pressure"] = p["ap_hi"] - p["ap_lo"]
    p["map"] = (p["ap_hi"] + 2 * p["ap_lo"]) / 3
    p["bp_stage"] = p.apply(bp_stage, axis=1)
    p["bmi_class"] = pd.cut(p["bmi"], [0, 18.5, 25, 30, 100], labels=[0, 1, 2, 3], right=False).astype(int)
    p = p[FEATURES]
    risk = best_model.predict_proba(p)[0, 1]
    phi = shapley_values(explain_model, p.values[0].astype(float), background, n_perm=100)
    top = np.argsort(phi)[::-1][:3]
    reasons = ", ".join(f"{FEATURES[j]} ({phi[j]:+.0%})" for j in top if phi[j] >= 0.01) or "no important risk factor"
    decision = "⚠️ HIGH RISK → refer for cardiology check-up" if risk >= THRESHOLD else "✅ Low risk → routine follow-up"
    print(f"Risk = {risk:.0%}  |  {decision}\n   Main factors increasing risk: {reasons}\n")

print("Patient A: 42-year-old active woman, 120/80, normal cholesterol, BMI ~22")
heart_risk(age=42, is_male=0, height=165, weight=60, ap_hi=120, ap_lo=80)
print("Patient B: 60-year-old man, 160/100, cholesterol well above normal, BMI ~32, not active")
heart_risk(age=60, is_male=1, height=175, weight=98, ap_hi=160, ap_lo=100, cholesterol=3, active=0)
print("Patient C: 55-year-old woman, 135/85, cholesterol above normal")
heart_risk(age=55, is_male=0, height=160, weight=72, ap_hi=135, ap_lo=85, cholesterol=2)

# %% [markdown]
# ## 13. Conclusion
#
# ### What I did
# 1. **Cleaned** 70,000 patient records, removing ~2% of impossible values with clear, documented rules.
# 2. **Engineered** medical features (BMI, pulse pressure, mean arterial pressure, AHA hypertension stages) and showed with an ablation study that they make the model easier to explain, without changing accuracy.
# 3. **Proved** with statistical tests *and effect sizes* that blood pressure, age and cholesterol are the key factors, while self-reported lifestyle factors are weak.
# 4. **Compared 7 models** with 5-fold cross-validation, **tuned** the best ones, built a **stacking ensemble**, and chose the final model (tuned Gradient Boosting) with **Occam's razor**.
# 5. **Adapted the model to medicine**: a lower decision threshold that catches **≈80% of sick patients**, and checked that probabilities are **well calibrated**.
# 6. **Explained** the model with permutation importance, partial dependence and **Shapley values coded from scratch**.
# 7. **Checked fairness**: no gender bias, but a real age effect (young sick patients are missed more often), with a proposed fix.
# 8. Built a **risk calculator** that gives a risk, a decision and the reasons.
#
# ### Main findings
# - The final model reaches about **73% accuracy and 0.80 ROC-AUC** on unseen patients, which is in line with the best published results on this dataset.
# - **Blood pressure is the single most important factor**, then age and cholesterol. The model learned on its own that risk jumps between 120 and 140 mmHg, exactly like the medical definition of hypertension.
# - The performance ceiling is caused by the **data**, not the model: identical patients often have different diagnoses.
#
# ### Limitations
# - Missing key medical information (ECG, family history, exact cholesterol values, medication).
# - Smoking, alcohol and activity are **self-reported** and probably under-reported.
# - The data comes from one source; the model should be **validated on another hospital's patients** before real use.
# - This is a **decision-support** tool: it helps the doctor, it does **not** replace the doctor.
#
# ### Future work
# - Add richer clinical data (ECG signals, lab values) → expected to break the 73% ceiling.
# - External validation on a different population.
# - Deploy the risk calculator as a small web application for clinicians.
