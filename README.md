# 📊 Applied Machine Learning Portfolio: Regression & Classification

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Pandas](https://img.shields.io/badge/Pandas-1.0%2B-darkblue?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.18%2B-blue?logo=numpy&logoColor=white)](https://numpy.org/)

A comprehensive portfolio showcasing hands-on implementations of core machine learning techniques using Python and Scikit-Learn. Spanning both **Regression** and **Classification** domains, this repository demonstrates end-to-end machine learning pipelines—from exploratory analysis and categorical encoding to robust validation, model tuning, and production serialization.

---

## 🌟 Key Highlights

- **Diverse Algorithm Profiles:** Showcases Simple/Multiple Linear Regression, AdaBoost Regression, Random Forest Regression, and Support Vector Machine (SVM) Classification.
- **Model Persistence & Deployment Ready:** Serialized production-ready models using Python's `pickle` library, allowing instant integration into inference APIs.
- **Methodological Rigor:** Highlights complete workflows including feature scaling (Standardization), train-test splitting, categorical variable encoding (One-Hot), and comprehensive performance metrics.
- **R² Accuracy Clarification:** Rectified a common naming misconception in Exercise 4—identifying that it leverages a **Random Forest Regressor** to predict continuous insurance charges (achieving an R² of `0.833`), rather than performing classification.

---

## 📂 Project Directory Structure

```directory
.
├── README.md                                    # Root Documentation (You are here)
│
├── exercise_1/                                  # 📈 Salary Prediction
│   ├── Simple Linear Regression.ipynb           # Jupyter pipeline
│   ├── Salary_Data.csv                          # Dataset (30 samples)
│   └── finalized_model_linear.sav               # Serialized Linear Regressor
│
├── exercise_2/                                  # 🚀 Startup Profit Optimization
│   ├── 1.Multiple Linear Regression.ipynb       # Jupyter pipeline
│   ├── 50_Startups.csv                          # Dataset (50 samples)
│   └── finalized_model_multiple_linear.sav      # Serialized Multiple Linear Regressor
│
├── exercise_3/                                  # ⚡ Insurance Premium Forecasting (AdaBoost)
│   ├── Adaptive Boost Regression ...ipynb       # Hyperparameter exploration
│   ├── insurance_pre.csv                        # Dataset (1,338 samples)
│   └── finalized_model_AdaBoost.sav             # Serialized Boosting Regressor
│
├── exercise_4/                                  # 🌳 Insurance Premium Forecasting (Random Forest)
│   ├── Random Forest Classifier.ipynb           # Regression pipeline (using RandomForestRegressor)
│   └── insurance_pre.csv                        # Reused Dataset (1,338 samples)
│
└── exercise_5/                                  # 🎯 Target Ad Conversion
    ├── Support Vector Machine Classification ...ipynb # Classification pipeline
    └── Social_Network_Ads.csv                   # Dataset (400 samples)
```

---

## 🔬 Exercises Deep-Dive & Performance Summary

| Exercise | Task & Objective | Algorithm Used | Target Feature | Primary Metric | Model Saved? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | **Salary Prediction**<br>Predict professional compensation based on tenure | **Simple Linear Regression** | `Salary` (USD) | **$R^2$ Score: `0.974`** | **Yes** (`.sav`) |
| **02** | **Startup Profits**<br>Model profitability from corporate expenditure profiles | **Multiple Linear Regression** | `Profit` (USD) | **$R^2$ Score: `0.936`** | **Yes** (`.sav`) |
| **03** | **Medical Insurance**<br>Model healthcare premiums using adaptive boosting | **AdaBoost Regression** | `Charges` (USD) | **$R^2$ Score: `0.862`** | **Yes** (`.sav`) |
| **04** | **Medical Insurance**<br>Model healthcare premiums using ensemble decision trees | **Random Forest Regression** | `Charges` (USD) | **$R^2$ Score: `0.833`** | No |
| **05** | **Ad Conversions**<br>Classify user purchase behavior based on demographic ads targeting | **SVM Classifier**<br>(Radial Basis RBF Kernel) | `Purchased` (Binary) | **Accuracy: `79.17%`**<br>Precision (Class 1): `90%` | No |

---

## 🛠️ Detailed Walkthrough & Analysis

### 📈 Exercise 1: Salary Prediction (Simple Linear Regression)
- **Objective:** Predict an employee's salary given their years of professional experience.
- **Process:** Evaluates the direct linear relationship between tenure and compensation.
- **Performance:** Achieved a top-tier **R² score of `0.974`**, indicating an extremely strong correlation.
- **Status:** Model successfully trained, evaluated, and serialized.

### 🚀 Exercise 2: Startup Profit Prediction (Multiple Linear Regression)
- **Objective:** Predict the profit of a startup based on its R&D, Administration, and Marketing spend alongside its state of operation.
- **Process:**
  - Applied **One-Hot Encoding** to handle the categorical `State` variable.
  - Demonstrated how multiple features collaboratively drive venture profitability.
- **Performance:** Achieved an **R² score of `0.936`**, demonstrating the strong predictive power of combined financial indicators.
- **Status:** Model serialized for production use.

### ⚡ Exercise 3: Medical Insurance Prediction (AdaBoost Regression)
- **Objective:** Forecast personal medical insurance charges using demographic and lifestyle attributes.
- **Process:**
  - Leveraged **AdaBoost Regression**, an ensemble technique that sequentially fits weak learners to minimize residual errors.
  - Tested multiple loss functions (`linear`, `square`, `exponential`) and estimator ranges.
- **Performance:** The optimized configuration (using the default `linear` loss and 50/100 estimators) yielded an **R² score of `0.862`**.
- **Status:** Serialized finalized model.

### 🌳 Exercise 4: Medical Insurance Prediction (Random Forest Regression)
- **Objective:** Predict medical insurance charges using ensemble bagging methods.
- **Clarification:** Despite the notebook naming convention (`Random Forest Classifier.ipynb`), the target variable (`Charges`) is continuous. The script appropriately implements a **Random Forest Regressor** with 10 estimators.
- **Performance:** Achieved a respectable **R² score of `0.833`**.
- **Status:** Explored training dynamics; notebook contains comprehensive evaluation code.

### 🎯 Exercise 5: Social Ad Conversion (Support Vector Classifier)
- **Objective:** Classify whether a social network user purchased a product after clicking on an advertisement.
- **Process:**
  - Employs a **Support Vector Machine (SVC)** classifier equipped with a non-linear **Radial Basis Function (RBF) Kernel**.
  - Utilized rigorous **Feature Scaling** (Standardization) to normalize age and salary inputs prior to boundary calculation.
- **Performance:**
  - Overall **Accuracy: `79.17%`** (95/120 correct predictions in the test set).
  - **Precision (Class 1 - Purchased): `90.0%`**, showcasing high confidence in positive targeting predictions.
  - **Confusion Matrix:**
    ```text
    [[77  2]   -> [True Negatives: 77,  False Positives: 2]
     [23 18]]  -> [False Negatives: 23, True Positives: 18]
    ```

---

## 🚀 Quick Setup & Installation

Follow these steps to run the interactive Jupyter notebooks locally:

### 1. Clone the Repository
```bash
git clone https://github.com/ayushks1ngh/ml-assignment-clg.git
cd ml-assignment-clg
```

### 2. Set Up a Virtual Environment (Recommended)
Using Python's standard `venv` library:
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

### 3. Install Dependencies
Ensure you have up-to-date ML libraries installed:
```bash
pip install --upgrade pip
pip install pandas numpy scikit-learn matplotlib jupyter notebook
```

### 4. Run Jupyter Notebook
```bash
jupyter notebook
```
Navigate to any exercise folder and open the corresponding `.ipynb` file to run the training and evaluation steps!

---

## 💾 How to Load and Reuse Serialized Models

You can instantly load the `.sav` models in your application to perform inference without retraining. Here is a production-ready Python example:

```python
import pickle
import numpy as np

# 1. Path to your serialized model
model_path = 'exercise_1/finalized_model_linear.sav'

# 2. Load the model from disk in Read-Binary mode ('rb')
with open(model_path, 'rb') as file:
    loaded_model = pickle.load(file)

print("⚡ Model successfully loaded from disk!")

# 3. Predict for a new data point
# Example: Predict salary for an employee with 6.5 years of experience
new_data = np.array([[6.5]])
prediction = loaded_model.predict(new_data)

print(f"💼 Predicted Salary: ${prediction[0]:,.2f}")
```
