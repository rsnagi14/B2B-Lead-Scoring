# Predictive Lead Scoring to Optimize B2B Sales Efficiency

## 1. Business Problem

This project addresses a common business challenge: sales team inefficiency. For a fictional B2B software company, a high volume of inbound marketing leads overwhelms the sales team, making it difficult to prioritize outreach. This results in time wasted on low-quality leads while high-potential prospects go cold.

The goal of this project is to build a machine learning model that scores and ranks new leads based on their probability of converting, enabling the sales team to focus their efforts and significantly improve their efficiency.

## 2. Methodology: An Iterative Approach

This project followed a realistic, iterative data science workflow to demonstrate a process of continuous improvement.

### Model V1: The Baseline
*   **Features Used:** Basic, readily available features like lead `origin` and time-based features (`day_of_week`, `hour`).
*   **Result:** The initial XGBoost model achieved an **AUC of 0.5984**. This was only slightly better than random chance, indicating the features were not strong enough.

### Model V2: Improvement with Feature Engineering
*   **Hypothesis:** The `landing_page_id`, a high-cardinality feature, was hypothesized to contain a strong signal about a lead's intent.
*   **Technique:** To avoid the "curse of dimensionality," a leak-proof **Target Encoding** strategy was implemented. Conversion rates were calculated for each landing page *only on the training data* and then mapped to both the train and test sets.
*   **Result:** The improved V2 model achieved an **AUC of 0.6416**, a clear and measurable improvement over the baseline.

## 3. Key Results & Business Impact

The final V2 model provides significant, quantifiable business value, as demonstrated by the **Lift Chart**.

Lift Chart (../b2b-lead-scoring\Lift_Chart.png)

The analysis shows:
*   The top 10% of leads (Decile 1) are **~1.256 times more likely to convert** than an average lead.
*   The top 30% of leads (Deciles 1-3) have an average **lift of over ~1.55x**, representing a pool of extremely high-quality prospects.

By focusing on just the top 30% of leads, the sales team can drastically increase their conversion rate and efficiency.

## 4. Technologies Used
*   **Language:** Python
*   **Libraries:** Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn
*   **Environment:** Jupyter Notebook

## 5. How to Run this Project
1.  Clone the repository: `git clone https://github.com/rsnagi14/b2b-lead-scoring.git`
2.  Navigate to the project directory: `cd b2b-lead-scoring`
3.  Create and activate a virtual environment.
4.  Install the required dependencies: `pip install -r requirements.txt`
5.  Launch the Jupyter Notebook: `jupyter notebook lead_scoring_analysis.ipynb`