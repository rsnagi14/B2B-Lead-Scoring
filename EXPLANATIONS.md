# Project Explanations: Predictive Lead Scoring

This document provides a detailed breakdown of the concepts, libraries, and code used in the `lead_scoring_analysis.ipynb` notebook. It is designed to be accessible to readers with varying levels of technical background.

## 1. Core Concepts Explained

### What is Predictive Lead Scoring?
Predictive Lead Scoring is a machine learning technique used to determine which potential customers (leads) are most likely to convert into paying customers. Instead of treating all leads equally, it assigns a numerical "score" to each one. This allows a sales team to prioritize their time and effort on the most promising leads, increasing their efficiency and conversion rates.

### The Iterative Modeling Process (V1 vs. V2)
Real-world data science is rarely a linear process. This project deliberately shows an iterative workflow:
*   **Model V1** was a baseline attempt using simple features. Its performance was weak, proving that a more thoughtful approach was needed.
*   **Model V2** was an improved version built after analyzing V1's weaknesses. We engineered a more powerful feature (`landing_page_score`) which dramatically improved performance. This process demonstrates critical thinking and problem-solving.

### Key Performance Metrics
*   **AUC (Area Under the Curve) - ROC (Receiver Operating Characteristic) Curve:** This is a primary metric for classification models.
    *   **What it is:** An AUC score ranges from 0.0 to 1.0. It measures the model's ability to distinguish between the two classes (in our case, `converted` vs. `not converted`).
    *   **Interpretation:**
        *   An AUC of **0.5** means the model is no better than a random guess.
        *   An AUC of **1.0** means the model is a perfect classifier.
        *   A score of **0.7-0.8** is generally considered good, and **0.8-0.9** is excellent.
    *   The **ROC Curve** itself plots the True Positive Rate against the False Positive Rate at various thresholds, showing the trade-offs of the model. A better model's curve bows further up and to the left.

*   **Lift Chart & Deciles:** This metric is crucial for demonstrating business value.
    *   **Decile:** A decile is one of ten equal groups a set of data can be divided into. In our project, we rank all leads by their predicted score (probability) from highest to lowest and then split them into 10 groups. "Decile 1" contains the top 10% of highest-scored leads.
    *   **Lift:** Lift measures how much better our model is at identifying converting leads compared to random chance. If the average conversion rate is 10% and the conversion rate in Decile 1 is 30%, the lift for that decile is 3x (30% / 10%). It tells the sales team, "Focusing on this group is 3 times more effective than calling leads randomly."

### Key Machine Learning Terms
*   **XGBoost (Extreme Gradient Boosting):** A powerful and popular machine learning algorithm. It's a type of "ensemble" model, meaning it builds hundreds or thousands of simple decision trees sequentially, with each new tree correcting the errors of the previous one. It is known for its high performance and accuracy.
*   **Logistic Regression:** A fundamental classification algorithm used as a "baseline" model. It's simpler and faster than XGBoost and provides a good starting point to measure improvements against.
*   **Feature Engineering:** The process of creating new, informative features from the existing raw data. Our creation of `contact_day_of_week` from a date or the `landing_page_score` are examples of feature engineering. This is often the most impactful part of a machine learning project.
*   **Target Encoding:** An advanced feature engineering technique used for categorical features with many unique values (high cardinality). It replaces each category with the average value of the target variable for that category. In our case, we replaced each `landing_page_id` with its historical conversion rate.
*   **Data Leakage:** A critical error in machine learning where information from the test set (the "answers") accidentally contaminates the training process. Our V2 model corrects a leakage issue from V1 by calculating target encoding rates *only* on the training data.
*   **Class Imbalance:** A common problem where one class in the target variable is much more frequent than the other (e.g., 90% of leads don't convert, 10% do). This can bias the model. We handle it with the `scale_pos_weight` parameter in XGBoost, which tells the model to pay much more attention to the minority class (the converting leads).

## 2. Python Libraries Explained

*   **Pandas:** The primary library for data manipulation and analysis in Python. It provides the "DataFrame," a powerful table-like structure for holding and working with our data.
*   **NumPy:** The fundamental package for numerical computation. It's the backbone for many other libraries, including Pandas and Scikit-learn.
*   **Matplotlib & Seaborn:** These are data visualization libraries used to create the charts and plots in the notebook (like the bar chart and ROC curve). Seaborn is built on top of Matplotlib and provides more aesthetically pleasing default styles.
*   **Scikit-learn:** The most important machine learning library in Python. We used it for:
    *   `train_test_split`: To split our data into training and testing sets.
    *   `Pipeline`: To chain together preprocessing and modeling steps into a professional workflow.
    *   `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`: To handle preprocessing tasks like scaling numerical data and encoding categorical data.
    *   `LogisticRegression`: Our baseline model.
    *   `roc_auc_score`, `roc_curve`: To evaluate our models.
*   **XGBoost:** The library that provides the high-performance `XGBClassifier` algorithm, our final model.

## 3. Code Walkthrough by Cell

Here is a line-by-line explanation of the key code cells in `lead_scoring_analysis.ipynb`.

---

#### **Cell 4: Data Preparation**
```python
# Loads the two CSV files into Pandas DataFrames.
leads_df = pd.read_csv('data/olist_marketing_qualified_leads_dataset.csv')
deals_df = pd.read_csv('data/olist_closed_deals_dataset.csv')

# Fills any missing (NaN) values in the 'origin' column with the string 'unknown'.
leads_df['origin'].fillna('unknown', inplace=True)

# Creates a list of all unique mql_id's that are in the deals_df (i.e., leads that converted).
converted_mql_ids = deals_df['mql_id'].unique()

# Creates the target variable 'converted'. It checks if each mql_id in leads_df is present in our converted list. Returns True/False, which .astype(int) converts to 1/0.
leads_df['converted'] = leads_df['mql_id'].isin(converted_mql_ids).astype(int)

# Converts the 'first_contact_date' column from text to a proper datetime format that we can work with.
leads_df['first_contact_date'] = pd.to_datetime(leads_df['first_contact_date'])

# Extracts the day of the week (0=Monday, 6=Sunday) from the date and creates a new column.
leads_df['contact_day_of_week'] = leads_df['first_contact_date'].dt.dayofweek

# Extracts the hour (0-23) from the date and creates a new column.
leads_df['contact_hour'] = leads_df['first_contact_date'].dt.hour

# Creates a binary feature: 1 if the day is Saturday (5) or Sunday (6), otherwise 0.
leads_df['is_weekend'] = leads_df['contact_day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
```

---

#### **Cell 8: V1 Preprocessing and Splitting**
```python
# Creates the feature set X by dropping all identifier, target, and raw columns we don't need for V1.
X_v1 = leads_df.drop(['converted', 'mql_id', 'landing_page_id', 'first_contact_date'], axis=1)

# Creates the target series y.
y_v1 = leads_df['converted']

# Defines which columns are categorical and which are numerical for the pipeline.
categorical_features_v1 = ['origin']
numerical_features_v1 = X_v1.columns.drop(categorical_features_v1)

# Sets up a transformer. This tells the pipeline to apply StandardScaler to numerical columns and OneHotEncoder to categorical columns.
preprocessor_v1 = ColumnTransformer(...)

# Splits the data into 80% for training and 20% for testing. `stratify=y` ensures the proportion of converted leads is the same in both sets.
X_train_v1, X_test_v1, y_train_v1, y_test_v1 = train_test_split(...)
```

---

#### **Cell 13: V2 Leak-Proof Feature Engineering**
```python
# We split the data BEFORE doing any target encoding to prevent data leakage.
X_train, X_test, y_train, y_test = train_test_split(...)

# Calculates the global average conversion rate from the TRAINING data only.
global_mean_train = y_train.mean()

# Creates a dictionary mapping each landing_page_id to its conversion rate, calculated ONLY from the TRAINING data.
conversion_rates = X_train.join(y_train).groupby('landing_page_id')['converted'].mean().to_dict()

# Uses the `map` function to create the new 'landing_page_score' feature by looking up each ID in our learned dictionary.
X_train['landing_page_score'] = X_train['landing_page_id'].map(conversion_rates)
X_test['landing_page_score'] = X_test['landing_page_id'].map(conversion_rates)

# If a landing page appeared in the test set but not the training set, its score will be missing (NaN). We fill these with the global average from the training set.
X_test['landing_page_score'].fillna(global_mean_train, inplace=True)
```

---

#### **Cell 16: Lift Chart Generation**
```python
# Creates a new DataFrame containing the true outcomes (y_test) and the predicted probabilities from our model.
results_df = pd.DataFrame({'actual': y_test, 'probability': y_pred_proba_xgb_v2})

# Sorts the leads from highest predicted probability to lowest.
results_df = results_df.sort_values(by='probability', ascending=False)

# Splits the sorted data into 10 equal-sized groups (deciles).
results_df['decile'] = pd.qcut(results_df['probability'], 10, labels=False, duplicates='drop')

# For each decile, calculates the average of the 'actual' column, which is the true conversion rate for that group.
lift_df = results_df.groupby('decile')['actual'].mean().to_frame().rename(...)

# Calculates the overall average conversion rate of the test set to use as our baseline.
baseline_conversion_rate = y_test.mean()

# Creates the 'lift' column by dividing each decile's conversion rate by the baseline rate.
lift_df['lift'] = lift_df['conversion_rate'] / baseline_conversion_rate