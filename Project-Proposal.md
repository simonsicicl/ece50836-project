# Project Proposal: Predicting Term Deposit Subscriptions in Bank Marketing

## 1. Introduction
**Problem Statement:**
Direct marketing campaigns (specifically phone calls) are a primary strategy for banking institutions to sell term deposits. However, these campaigns are resource-intensive and often suffer from low conversion rates. [cite_start]The goal of this project is to solve a real-world business problem: optimizing marketing efficiency by identifying the right target audience[cite: 8].

**Impact:**
By predicting which clients are most likely to subscribe to a term deposit, the bank can prioritize high-potential customers. [cite_start]This reduces the number of unnecessary calls, minimizes disturbance to uninterested clients, and significantly increases the conversion rate and return on investment (ROI)[cite: 21].

## 2. Problem Formulation
* [cite_start]**Data Mining Task:** Classification[cite: 9, 22].
* [cite_start]**Input:** A set of features describing the client (e.g., age, job, marital status, education, credit default status) and the context of the current contact (e.g., call duration, day of week)[cite: 22].
* **Output:** A binary label indicating whether the client will subscribe to the term deposit:
    * `1` (Yes - Client subscribes)
    * [cite_start]`0` (No - Client does not subscribe)[cite: 22].

## 3. Datasets
* [cite_start]**Source:** UCI Machine Learning Repository - **Bank Marketing Data Set**[cite: 10, 11].
    * URL: `https://archive.ics.uci.edu/ml/datasets/bank+marketing`
* **Statistics:**
    * The dataset contains approximately 45,211 instances (rows).
    * [cite_start]There are roughly 17 attributes (columns), including both numerical (e.g., balance, age) and categorical (e.g., job, education) variables[cite: 23].
* **Anticipated Preprocessing:**
    * Handling categorical variables using One-Hot Encoding.
    * [cite_start]Scaling numerical features (Standardization) to ensure distance-based algorithms work correctly[cite: 15, 23].
    * Checking for and handling missing values.

## 4. Algorithms
[cite_start]To evaluate performance comprehensively and fulfill the course bonus requirement of comparing algorithms [cite: 44][cite_start], I will implement and compare four classification techniques covered in the syllabus[cite: 138]:

1.  **Decision Tree:**
    * [cite_start]**Reason:** Used as a baseline model due to its interpretability and ability to handle mixed data types[cite: 138].
2.  **Support Vector Machine (SVM):**
    * [cite_start]**Reason:** To test performance in finding the optimal hyperplane and evaluating how it handles the feature space compared to tree-based methods[cite: 138].
3.  **Random Forest:**
    * **Reason:** To demonstrate ensemble learning with bagging. [cite_start]Random Forest reduces overfitting by training multiple decision trees on different subsets of data and features[cite: 138].
4.  **Gradient Boosting:**
    * **Reason:** To demonstrate advanced ensemble learning with boosting. Gradient Boosting builds trees sequentially, where each new tree corrects errors made by previous trees, often achieving superior performance on complex datasets.

## 5. Experimental Plan
[cite_start]The following steps outline the experiment process to ensure a rigorous evaluation[cite: 39]:

### Step 1: Data Preprocessing
* Load the data using Pandas.
* **Encoding:** Convert categorical variables (e.g., 'job', 'marital') into numeric format using `OneHotEncoder` or `get_dummies`.
* **Scaling:** Apply `StandardScaler` to numerical columns ('age', 'balance').
* **Imbalance Handling:** The dataset is likely imbalanced. I will visualize the class distribution and consider using stratified sampling during the split.

### Step 2: Training and Testing Split
* Split the dataset into a Training Set (80%) and a Testing Set (20%) to simulate real-world prediction on unseen data.

### Step 3: Model Implementation & Training
* Implement the four selected algorithms using Python's `scikit-learn` library.
* [cite_start]Train each model on the same Training Set[cite: 24].

### Step 4: Evaluation Metrics
Since this is a marketing problem where costs of False Negatives and False Positives differ, simple accuracy is insufficient. I will use:
* **Confusion Matrix:** To visualize True Positives and False Positives.
* **Precision & Recall:** To understand the trade-off between prediction quality and quantity.
* **F1-Score:** The harmonic mean of precision and recall (crucial for imbalanced data).
* [cite_start]**ROC-AUC Score:** To measure the model's ability to distinguish between classes[cite: 25, 40].

## 6. AI Usage Disclosure Statement
* [cite_start]**Question:** "Did you use any AI tools (such as ChatGPT, Microsoft CoPilot, or similar) in completing this project? If so, please briefly describe how you used them (e.g., writing the codes, writing the report, etc.) and which specific AI tools you used." [cite: 27-29]
* **Answer:** [ *Please insert your actual usage here, e.g.:* Yes. I used ChatGPT to help debug specific Python syntax errors in the data preprocessing stage and to brainstorm the structure of this proposal. No AI tools were used to generate the core analysis or write the final report text. ]