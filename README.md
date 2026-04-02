# MRI Age Prediction: Regression & Classification Pipelines

Determining a subject's age from neuroimaging data is a complex challenge. This project implements an end-to-end machine learning study to predict participant age utilizing physiological and biometric features extracted from MRI scans. 

To maximize the diagnostic value of the data, this repository features two distinct approaches: a continuous regression pipeline to predict exact age, and a binary classification pipeline to categorize subjects by age brackets.

### Methodology & Tech Stack
* **Language/Environment:** Python, Jupyter Notebook
* **Data Processing:** Handled data cleaning and removed missing values to prepare the clinical data for modeling.
* **Pipeline 1 (Regression):** Support Vector Regression (SVR) utilizing Nested Cross-Validation to rigorously tune the `C` hyperparameter and evaluate model generalization.
* **Pipeline 2 (Classification):** Logistic Regression with nested hold-out validation to categorize subjects into distinct developmental age brackets (<= 11 years vs. >= 12 years).

### Results & Visualizations

#### 1. Regression Performance
The primary metric for evaluating continuous prediction was Mean Absolute Error (MAE). The nested CV SVR approach demonstrated a reliable capacity to predict age from the extracted neuroimaging features.
![Predicted vs True Age](images/predicted_vs_true_age.png)

#### 2. Classification Performance
The Logistic Regression model's discriminative ability was evaluated using the Receiver Operating Characteristic (ROC) curve, achieving strong Area Under the Curve (AUC) metrics on the test sets.
![ROC Curve](images/roc_curve_classification.png)

### Repository Structure
* `/notebooks`: Contains the core Jupyter Notebooks detailing the EDA, regression, and classification pipelines.
* `/images`: Visualizations generated during EDA and model evaluation.