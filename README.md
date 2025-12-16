# IBM HR Analytics: Employee Attrition Prediction 📊

A machine learning project that predicts employee attrition using IBM HR analytics data.  The project includes a Streamlit web application for interactive predictions.

## Project Overview

This project analyzes employee data to predict the likelihood of attrition (employees leaving the organization). It uses various employee attributes such as age, job role, satisfaction levels, and compensation details to make predictions.

## Features

- **Interactive Web Application**: User-friendly Streamlit interface for real-time predictions
- **Machine Learning Model**:  Trained model with preprocessing pipeline (scaling and encoding)
- **Comprehensive Input Parameters**: 
  - Personal details (age, gender, marital status)
  - Work details (department, job role, years at company)
  - Satisfaction metrics (job satisfaction, work-life balance, environment satisfaction)
  - Compensation details (monthly income, salary hike, stock options)

## Repository Structure

```
├── app.py                    # Streamlit web application
├── ibm. ipynb                 # Jupyter notebook with model training and EDA
├── ibm. csv                   # IBM HR Analytics dataset
├── ibm_hr_model.pkl          # Trained machine learning model
└── requirements.txt          # Python dependencies
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/rohitkumarjainhcstit22/IBM-HR-Analytics-Employee-Attrition-Prediction.git
cd IBM-HR-Analytics-Employee-Attrition-Prediction
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the Streamlit application:
```bash
python -m streamlit run app.py
```

2. Open your browser and navigate to the provided local URL (typically `http://localhost:8501`)

3. Enter employee details in the form and click "Predict Attrition" to get predictions

## Model Details

The model uses:
- **Ordinal Encoding** for ordered categorical variables
- **One-Hot Encoding** for nominal categorical variables
- **Standard Scaling** for numerical features
- **Classification Algorithm** to predict attrition probability

## Prediction Output

The application provides:
- Binary prediction (High Risk / Low Risk)
- Probability score of attrition
- Visual indicators for easy interpretation

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Pickle

## License

This project is open source and available for educational purposes.

## Author

[rohitkumarjainhcstit22](https://github.com/rohitkumarjainhcstit22)
