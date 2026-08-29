# Sales Lead Conversion Prediction

A machine learning project designed to predict the **conversion potential of sales leads** using CRM data from a remote MySQL database. The project applies data preprocessing, feature engineering, XGBoost classification, hyperparameter tuning, and decision-threshold optimisation to improve the identification of high-potential leads.

## 📌 Project Overview

The objective of this project is to classify sales leads based on their likelihood of conversion, helping sales teams prioritise leads for follow-up.

### 🎯 Objective

* Predict whether a sales lead has **high or low conversion potential**.
* Connect directly to a remote MySQL database for data ingestion.
* Clean and preprocess CRM data.
* Handle missing values and categorical variables.
* Train and optimise an XGBoost classification model.
* Tune the probability threshold to improve positive-class recall.
* Reduce missed opportunities for the sales team.

### 📊 Data Source

* **Database:** MySQL
* **Table:** `project_sales.data`
* **Records:** 7,422 lead interactions
* **Target:** Lead conversion potential

### Target Mapping

**High Potential (1):**

* `converted`
* `in progress positive`
* `potential`

**Low Potential (0):**

* `junk lead`
* `not responding`
* `just enquiry`
* `lost`
* `long term`
* Other low-conversion statuses

---

## 🔄 Machine Learning Workflow

```text
MySQL Database
      ↓
Data Ingestion
      ↓
PII Removal
      ↓
Missing Value Imputation
      ↓
Category Standardisation
      ↓
One-Hot Encoding
      ↓
Stratified Train-Test Split
      ↓
XGBoost Model
      ↓
RandomizedSearchCV
      ↓
Decision Threshold Tuning
      ↓
Model Evaluation
```

---

## 🧹 Data Preprocessing & Feature Engineering

### 1. PII Removal

Identifying customer information was removed before modelling:

* `EMAIL`
* `Mobile`

This helps protect customer privacy and prevents personally identifiable information from influencing model predictions.

### 2. Missing Value Handling

Missing values in important CRM attributes were replaced with `Unknown`, including:

* `Source`
* `Sales_Agent`
* `Location`
* `Product_ID`

### 3. Category Standardisation

Related traffic sources were grouped into broader categories.

For example:

```text
google
facebook
     ↓
online
```

This reduces unnecessary category fragmentation.

### 4. Categorical Encoding

Categorical features were converted into numerical features using one-hot encoding:

```python
pd.get_dummies(drop_first=True)
```

### 5. Train-Test Split

The dataset was divided using an **80:20 stratified train-test split**.

Stratification ensures that the target-class distribution remains approximately consistent across the training and testing datasets.

---

## 🤖 Machine Learning Model

### XGBoost Classifier

The project uses **XGBoost** as the primary classification algorithm.

XGBoost was selected because it performs well on structured/tabular datasets and can capture nonlinear relationships between CRM features.

### Hyperparameter Tuning

`RandomizedSearchCV` with **3-fold cross-validation** was used to search for suitable model parameters, including:

* `n_estimators`
* `max_depth`
* `learning_rate`
* `subsample`
* `colsample_bytree`

The tuned XGBoost model was trained using:

```python
eval_metric='logloss'
```

---

## 🎚️ Decision Threshold Optimisation

The default classification threshold of **0.50** was adjusted to **0.35**.

A lower threshold makes the model more likely to classify a lead as high potential.

### Why?

For a sales team, missing a potentially valuable lead can be more costly than contacting some additional lower-probability leads.

Therefore, the threshold was adjusted to improve **Class 1 recall**.

---

## 📈 Model Performance

| Model Configuration                |   Accuracy | Class 1 Precision | Class 1 Recall | Class 1 F1-Score |
| ---------------------------------- | ---------: | ----------------: | -------------: | ---------------: |
| XGBoost – Default Threshold (0.50) | **75.96%** |          **0.67** |           0.37 |             0.48 |
| XGBoost – Tuned Threshold (0.35)   |     71.58% |              0.52 |       **0.60** |         **0.55** |

### 📌 Key Result

Changing the decision threshold from **0.50 → 0.35** increased Class 1 recall from:

**37% → 60%**

This represents a **23-percentage-point improvement in recall**, allowing the model to identify substantially more high-potential leads for sales follow-up.

The trade-off was a reduction in overall accuracy and precision, which is acceptable when the business priority is to **capture more potential sales opportunities**.

---

## 💼 Business Impact

The model can help sales teams prioritise leads by identifying customers with a higher probability of conversion.

With the threshold set to **0.35**, the model captures more high-potential leads that might otherwise be missed at the default 0.50 threshold.

This can support:

* Lead prioritisation
* Sales-agent follow-up
* Customer targeting
* Marketing campaign optimisation
* Reduction of missed sales opportunities

---

## ⚠️ Key Challenges & Solutions

### 1. Class Imbalance

**Challenge:**
The target variable contains an imbalance between high-potential and low-potential leads.

**Solution:**
Used stratified sampling and decision-threshold optimisation to improve minority-class detection.

### 2. High-Dimensional Feature Space

**Challenge:**
One-hot encoding generated a large number of features.

**Solution:**
XGBoost subsampling parameters such as `subsample` and `colsample_bytree` were tuned to improve model performance and reduce unnecessary feature usage.

### 3. Database Integration

**Challenge:**
The project required connecting directly to a remote MySQL database and converting database data into a format suitable for machine learning.

**Solution:**
Used `mysql-connector-python` with Pandas for database ingestion and preprocessing.

### 4. Balancing Precision and Recall

**Challenge:**
A default threshold of 0.50 resulted in relatively low recall for high-potential leads.

**Solution:**
The classification threshold was reduced to 0.35, increasing recall from **37% to 60%**.

---

## 🛠️ Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **MySQL**
* **mysql-connector-python**
* **Scikit-learn**
* **XGBoost**
* **Matplotlib**
* **Seaborn**
* **Jupyter Notebook**

---

## 📁 Project Structure

```text
Sales-Lead-Conversion-Prediction/
│
├── Notebook.ipynb
├── README.md
└── requirements.txt
```

> The project retrieves the sales dataset directly from the configured MySQL database.

---

## ⚙️ Installation & Setup

### 1. Install Dependencies

```bash
pip install pandas numpy seaborn matplotlib mysql-connector-python scikit-learn xgboost
```

### 2. Configure Database Connection

Update the MySQL connection details in the notebook with your database credentials.

```python
mysql.connector.connect(
    host="YOUR_HOST",
    user="YOUR_USERNAME",
    password="YOUR_PASSWORD",
    database="project_sales"
)
```

**Important:** Never upload your actual database username, password, host credentials, or other secrets to GitHub.

Use environment variables or a `.env` file for sensitive credentials.

### 3. Run the Notebook

```bash
jupyter notebook
```

Open the project notebook and execute the cells sequentially to:

1. Connect to MySQL.
2. Retrieve the sales data.
3. Clean and preprocess the dataset.
4. Engineer features.
5. Train the XGBoost model.
6. Perform hyperparameter tuning.
7. Optimise the classification threshold.
8. Evaluate model performance.

---

## 💡 Key Learnings

This project provided practical experience in:

* Connecting Python to MySQL databases
* Working with real-world CRM data
* Data cleaning and preprocessing
* PII removal
* Categorical feature encoding
* Handling missing values
* Stratified sampling
* XGBoost classification
* Hyperparameter tuning
* RandomizedSearchCV
* Probability threshold optimisation
* Precision-recall trade-offs
* Business-focused model evaluation

---

## 🚀 Future Improvements

* Implement automated feature selection.
* Compare XGBoost with Random Forest, LightGBM, and Logistic Regression.
* Perform more extensive cross-validation.
* Use SHAP for model interpretability.
* Build an automated lead-scoring pipeline.
* Deploy the model as a REST API.
* Create a Power BI dashboard for sales teams.
* Monitor model performance on new lead data.

---

## 👨‍💻 Author

**Vivek S Viraktamath**

BCA Graduate | Data Science & Analytics

**Skills:** Python · SQL · Machine Learning · Power BI · Excel · Pandas · NumPy · Scikit-learn · XGBoost

---

## ⭐ Support

If you find this project useful, consider giving the repository a ⭐ on GitHub.
