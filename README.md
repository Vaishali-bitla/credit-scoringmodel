# credit-scoringmodel
# Credit Scoring Model Using Machine Learning

## 📌 Project Overview

The Credit Scoring Model is a machine learning-based application designed to predict the credit risk of customers based on their financial information. It classifies applicants into Good Credit Risk and Bad Credit Risk categories using machine learning algorithms.

The project also provides an interactive web interface developed using Streamlit, allowing users to upload CSV datasets and receive credit risk predictions.

## 🎯 Objectives

- Predict customer credit risk using machine learning.
- Identify potential high-risk and low-risk applicants.
- Compare multiple machine learning algorithms.
- Evaluate model performance using standard evaluation metrics.
- Provide an interactive application for generating predictions.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Web Application:** Streamlit
- **Model Storage:** Joblib
- **Version Control:** Git and GitHub

## 🤖 Machine Learning Algorithms

The project implements the following algorithms:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

The models are evaluated and compared to identify the best-performing model.

## 📊 Model Evaluation Metrics

The model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score

## 📂 Project Structure

```text
Credit-Scoring-Model/
│
├── app.py
├── train.py
├── features.py
├── convert_arff.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── input_columns.json
│
└── outputs/
    └── model_metrics.csv
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Vaishali-bitla/credit-scoringmodel.git
```

### 2. Navigate to the Project Folder

```bash
cd credit-scoringmodel
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Required Libraries

```bash
pip install -r requirements.txt
```

## 🚀 How to Run the Project

### Step 1: Train the Machine Learning Model

```bash
python train.py
```

### Step 2: Launch the Streamlit Application

```bash
streamlit run app.py
```

### Step 3: Generate Predictions

1. Open the Streamlit application in your browser.
2. Upload a CSV dataset.
3. Generate credit risk predictions.
4. View the prediction results.
5. Download the predicted results as a CSV file.

## 📈 Project Features

- Data preprocessing and feature engineering.
- Multiple machine learning algorithms.
- Model performance comparison.
- Automated credit risk prediction.
- Interactive Streamlit interface.
- CSV upload and prediction download functionality.

## 🔮 Future Enhancements

- Improve model accuracy through hyperparameter tuning.
- Add more machine learning algorithms.
- Develop advanced data visualization features.
- Deploy the application on a cloud platform.
- Add explainable AI techniques for prediction transparency.

## 👩‍💻 Author

**Vaishali Bitla**

GitHub: https://github.com/Vaishali-bitla

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes only. It should not be used as the sole basis for real-world lending or financial decisions.
