# 📊 Predictive Modeling Portfolio: Regression & Classification

> **An End-to-End Implementation of Classic ML Workflows using Scikit-Learn**

This repository contains a curated collection of standard machine learning models, demonstrating clean engineering practices in python. The portfolio spans from simple linear estimators to advanced sequential boosting and non-linear classification hyperplanes.

---

## 📐 Pipeline Architecture

The workflow below illustrates the systematic data-to-production pipeline applied across the exercises:

```mermaid
graph TD
    A[Raw CSV Dataset] --> B{Pipeline Preprocessing}
    B -->|Categorical Variables| C[One-Hot Dummy Variable Encoding]
    B -->|Distance-Based Features| D[StandardScaler Feature Scaling]
    B -->|Direct Linear Features| E[Identity Mapping]
    C --> F[Train-Test Partitioning]
    D --> F
    E --> F
    F --> G[Model Training]
    G --> H{Evaluation & Analytics}
    H -->|Regression Tasks| I[Calculate R² Score]
    H -->|Classification Tasks| J[Construct Confusion Matrix & Accuracy]
    I --> K[Pickle Serialization .sav]
    J --> K
    K --> L[OOP Unified Inference Client]
```

---

## 🗄️ Model Registry & Performance Leaderboard

Every model in this repository is cataloged below, highlighting its architectural configuration and performance benchmarks:

| Registry ID | Model Domain | Core Estimator | Key Features | Target Variable | Benchmark Metric | Deployment File |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | Salary Prediction | `LinearRegression` | Years of Experience | `Salary` | **$R^2$ = `0.974`** | [finalized_model_linear.sav](file:///C:/Users/ayush/ml-assignment-clg/exercise_1/finalized_model_linear.sav) |
| **02** | Startup Valuation | `MultipleLinearRegression` | R&D, Admin, Marketing, State | `Profit` | **$R^2$ = `0.936`** | [finalized_model_multiple_linear.sav](file:///C:/Users/ayush/ml-assignment-clg/exercise_2/finalized_model_multiple_linear.sav) |
| **03** | Premium Prediction | `AdaBoostRegressor` | Age, BMI, Gender, Smoker, Region | `charges` | **$R^2$ = `0.862`** | [finalized_model_AdaBoost.sav](file:///C:/Users/ayush/ml-assignment-clg/exercise_3/finalized_model_AdaBoost.sav) |
| **04** | Premium Prediction | `RandomForestRegressor` | Age, BMI, Gender, Smoker, Region | `charges` | **$R^2$ = `0.833`** | *Notebook only* |
| **05** | Target Marketing | `SVC (Radial Basis Kernel)` | Age, Estimated Salary | `Purchased` | **Accuracy = `79.17%`** | *Notebook only* |

---

## 🛠️ Technical Specifications & Environment

| Component | Specification | Purpose |
| :--- | :--- | :--- |
| **Language** | `Python 3.8+` | Runtime environment |
| **Machine Learning** | `Scikit-Learn 1.0+` | Preprocessing, model training, validation, and metrics |
| **Data Manipulation** | `Pandas 1.3+` | Categorical encoding and CSV parsing |
| **Numerical Arrays** | `NumPy 1.20+` | Vectorized matrix mathematics |
| **Workspaces** | `Jupyter 1.0+` | Interactive execution and visualizations |

---

## 🔬 In-Depth Engineering Deep-Dives

### 📈 01. Simple Linear Regression (Salary Prediction)
* **Objective:** Map years of experience directly to professional compensation.
* **Architecture:** Solves the Ordinary Least Squares (OLS) optimization problem to establish a linear relationship: $\text{Salary} = \beta_0 + \beta_1(\text{Experience})$.
* **Engineering Intuition:** The OLS formulation assumes homoscedasticity and independent residuals. With an exceptional $R^2$ of **`0.974`**, the linear assumption is validated, proving tenure is a highly deterministic factor of salary in this target cohort.
* **Workspace:** [Simple Linear Regression.ipynb](file:///C:/Users/ayush/ml-assignment-clg/exercise_1/Simple%20Linear%20Regression.ipynb)

### 🚀 02. Multiple Linear Regression (Startup Valuation)
* **Objective:** Optimize corporate spending distributions (R&D, Administration, and Marketing) to maximize venture profit.
* **Architecture:** Fits a multi-variable linear model incorporating One-Hot encoded categorical geographic elements.
* **Engineering Intuition:** Dummy variables (e.g., California, Florida, New York) are encoded while dropping one column to avoid the *Dummy Variable Trap* (multicollinearity). The model achieves an $R^2$ of **`0.936`**. Feature analysis indicates R&D spend is the single most statistically significant predictor of corporate valuation.
* **Workspace:** [1.Multiple Linear Regression.ipynb](file:///C:/Users/ayush/ml-assignment-clg/exercise_2/1.Multiple%20Linear%20Regression.ipynb)

### ⚡ 03. Adaptive Boosting Regression (Premium Forecasting)
* **Objective:** Model healthcare charges based on demographics.
* **Architecture:** Employs an `AdaBoostRegressor` utilizing weak decision trees configured sequentially.
* **Engineering Intuition:** AdaBoost adjusts individual sample weights on subsequent iterations. The model minimizes a linear loss function against residuals, securing a robust $R^2$ of **`0.862`** that demonstrates notable resilience to skewed lifestyle distributions (such as smoking habits).
* **Workspace:** [Adaptive Boost Regression ...ipynb](file:///C:/Users/ayush/ml-assignment-clg/exercise_3/Adaptive%20Boost%20Regression%20for%20Insurance%20charges%20prediction.ipynb)

### 🌳 04. Random Forest Regression (Premium Forecasting)
* **Objective:** Model healthcare charges using parallel bagging decision trees.
* **Architecture:** Employs a `RandomForestRegressor` containing 10 decision boundaries.
* **Clarification:** While historically labeled a classifier in notebooks, the continuous nature of target premiums dictates a regression model. The pipeline implements standard regression metrics, achieving an $R^2$ of **`0.833`**.
* **Engineering Intuition:** By training multiple trees on bootstrap samples (bagging) and aggregating predictions, the model mitigates variance, avoiding overfitting typical of deep decision trees.
* **Workspace:** [Random Forest Classifier.ipynb](file:///C:/Users/ayush/ml-assignment-clg/exercise_4/Random%20Forest%20Classifier.ipynb)

### 🎯 05. Support Vector Classifier (Social Ad Conversion)
* **Objective:** Predict consumer purchase actions based on ad demographic parameters.
* **Architecture:** Support Vector Machine (SVC) equipped with a non-linear Radial Basis Function (RBF) Kernel.
* **Engineering Intuition:** SVC constructs hyperplanes in high-dimensional feature spaces. Because it computes Euclidean distance metrics, the difference in range between age (tens) and estimated salary (thousands) will distort boundary margins. To resolve this, **Standardization** (`StandardScaler`) is applied. The RBF model achieves a test accuracy of **`79.17%`** and a high precision of **`90.00%`** for positive purchases, demonstrating reliable marketing conversion modeling.
* **Workspace:** [Support Vector Machine ...ipynb](file:///C:/Users/ayush/ml-assignment-clg/exercise_5/Support%20Vector%20Machine%20Classification-%20Social%20Network%20Ads.ipynb)

---

## 🔌 Unified Production Inference Engine

To utilize the serialized `.sav` models in production scenarios, implement the following object-oriented client template:

```python
import pickle
import numpy as np
from typing import Any, List, Union

class PredictiveInferenceEngine:
    """
    A robust object-oriented client for deserializing and serving 
    pre-trained Scikit-Learn models in production endpoints.
    """
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = self._load_model()
        
    def _load_model(self) -> Any:
        """Loads binary serialized model weights from disk."""
        try:
            with open(self.model_path, 'rb') as file:
                return pickle.load(file)
        except FileNotFoundError:
            raise FileNotFoundError(f"Inference model was not found at: {self.model_path}")
        except Exception as e:
            raise RuntimeError(f"Error during model deserialization: {e}")

    def predict(self, features: Union[List[Any], np.ndarray]) -> np.ndarray:
        """
        Executes inference predictions against the loaded model.
        Supports single vectors or batch input arrays.
        """
        data = np.array(features)
        if len(data.shape) == 1:
            data = data.reshape(1, -1)
        return self.model.predict(data)

# Usage Demo:
if __name__ == "__main__":
    # Initialize predictor for simple linear salary model
    salary_predictor = PredictiveInferenceEngine("exercise_1/finalized_model_linear.sav")
    
    # Predict salary for an employee with 7.5 years of experience
    predicted_salary = salary_predictor.predict([7.5])
    print(f"💼 Projected Compensation: ${predicted_salary[0]:,.2f}")
```

---

## 🚀 Workspace Setup & Execution

Follow these steps to run the interactive pipelines locally:

### 1. Repository Acquisition
```bash
git clone https://github.com/ayushks1ngh/ml-assignment-clg.git
cd ml-assignment-clg
```

### 2. Environment Initialization
```bash
# Instantiate isolated Python virtual environment
python -m venv env

# Activate environment
# On Linux/macOS:
source env/bin/activate
# On Windows:
env\Scripts\activate
```

### 3. Installation of Packages
```bash
pip install --upgrade pip
pip install pandas numpy scikit-learn matplotlib jupyter
```

### 4. Interactive Lab Startup
```bash
jupyter notebook
```
*Open the notebook inside any exercise directory to run the cells.*
