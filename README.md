# Planetary Defense Analytics

### Asteroid Classification and Diameter Prediction Using Machine Learning

🚀 **Live Demo:** [Launch Planetary Defense Analytics App](https://planetary-defense-analytics-pxzownps6qdwy68imfc4yy.streamlit.app/)

## Project Overview

Planetary Defense Analytics is a machine learning project that uses NASA asteroid data to identify Potentially Hazardous Asteroids (PHAs) and predict asteroid diameters.

The project uses NASA Small-Body Database data and develops two machine learning solutions:

1. **PHA Classification:** Classifies asteroids as Potentially Hazardous (Y) or Non-Potentially Hazardous (N).
2. **Diameter Regression:** Predicts the approximate diameter of an asteroid in kilometers.

An interactive Streamlit application allows users to enter asteroid orbital and physical parameters and receive predictions from the trained models.

## Project Objectives

- Understand and analyze NASA asteroid data.
- Perform data cleaning and exploratory data analysis (EDA).
- Handle missing values and investigate outliers.
- Engineer and transform features for machine learning.
- Build a binary classification model for PHA identification.
- Build a regression model for asteroid diameter prediction.
- Evaluate and save trained machine learning models.
- Integrate the models into an interactive Streamlit application.

## Dataset Information

**Source:** NASA Small-Body Database

The original dataset contains:

- Total records: 958,524
- Total columns: 45
- Available PHA records: 938,603
- Available diameter records: 136,209

### Machine Learning Cases

| Case   | Problem Type          | Target   |
| ------ | --------------------- | -------- |
| Case 1 | Binary Classification | PHA      |
| Case 2 | Regression            | Diameter |

### Case 1 – PHA Classification

The target variable is `pha`.

- N – Not Potentially Hazardous
- Y – Potentially Hazardous

The dataset contains a highly imbalanced target distribution, so class imbalance was considered during model development.

### Case 2 – Diameter Regression

The target variable is `diameter`, measured in kilometers.

Only records with available diameter values are used for regression.

## Project Workflow

1. Dataset Understanding
2. Exploratory Data Analysis
3. Data Cleaning and Preprocessing
4. Feature Engineering
5. PHA Classification
6. Diameter Regression
7. Model Evaluation and Selection
8. Model Integration
9. Streamlit Application Development
10. Deployment

## Machine Learning Models

### PHA Classification

The following algorithms were evaluated:

- Logistic Regression
- Random Forest Classifier
- Extra Trees Classifier

Class imbalance was also investigated using SMOTE.

The selected baseline Random Forest model was saved for prediction.

**Saved model:** `pha_random_forest_baseline.pkl`

**Classification threshold:** `0.47`

### Diameter Regression

The following algorithms were evaluated:

- Linear Regression
- Random Forest Regressor
- Extra Trees Regressor

The selected Random Forest regression model was saved for prediction.

**Saved model:** `diameter_random_forest_baseline.pkl`

## Feature Engineering

Angular orbital features were converted into sine and cosine representations to preserve their circular nature.

### Classification Features

- H
- e
- a
- i
- n
- per_y
- om_sin
- om_cos
- w_sin
- w_cos
- ma_sin
- ma_cos

### Regression Features

- H
- albedo
- e
- a
- i
- n
- per_y
- om_sin
- om_cos
- w_sin
- w_cos
- ma_sin
- ma_cos

## Project Structure

```text
miniproject-2/
│
├── app/
│   ├── streamlit_app.py
│   └── pages/
│       ├── 1_PHA_Classification.py
│       └── 2_Diameter_Prediction.py
│
├── Data/
│   ├── featured/
│   └── processed/
│
├── models/
│   ├── diameter_random_forest_baseline.pkl
│   ├── pha_random_forest_baseline.pkl
│   └── pha_classification_threshold.pkl
│
├── notebooks/
│   ├── Day1_Dataset_Understanding.ipynb
│   ├── Day2_EDA_Preprocessing.ipynb
│   ├── Day3_Feature_Engineering.ipynb
│   ├── Day4_PHA_Classification.ipynb
│   ├── Day5_Diameter_Regression.ipynb
│   └── Day6_Model_Integration.ipynb
│
├── src/
│   ├── __init__.py
│   ├── model_loader.py
│   ├── pha_predict.py
│   ├── diameter_predict.py
│   └── predict.py
│
├── .gitattributes
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/planetary-defense-analytics.git
cd planetary-defense-analytics
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

The application will open in your browser.

## Streamlit Application

The application provides two prediction modules.

### PHA Classification

Users can enter asteroid orbital parameters and receive:

- PHA classification (Y/N)
- PHA prediction probability

### Diameter Prediction

Users can enter asteroid physical and orbital parameters and receive:

- Predicted asteroid diameter in kilometers

## Model Integration

The trained models are stored in the `models/` directory.

The prediction modules in `src/` load the saved models and perform predictions using the required engineered features.

Missing input feature values are handled through the saved preprocessing pipelines.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Joblib
- Streamlit
- Jupyter Notebook
- Git
- Git LFS

## Model Storage

Git LFS is used to manage the saved `.pkl` model files, including the large Random Forest regression model.

## Future Improvements

- Integrate updated NASA asteroid datasets.
- Improve model performance and evaluation.
- Add interactive asteroid dataset exploration.
- Enhance prediction visualizations.
- Monitor predictions using newly available asteroid observations.

## Author

**Planetary Defense Analytics – AI/ML Mini Project**

Developed as part of the HCL GUVI AI/ML learning program.
