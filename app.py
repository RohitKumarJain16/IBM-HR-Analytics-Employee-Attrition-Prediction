import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="IBM HR Analytics: Attrition Prediction",
    page_icon="📊",
    layout="wide"
)

# Load the model and preprocessors
@st.cache_resource
def load_model():
    with open('ibm_hr_model.pkl', 'rb') as f:
        data = pickle.load(f)
    return data

try:
    data = load_model()
    model = data['model']
    scaler = data['scaler']
    ordinal_encoder = data['ordinal_encoder']
    ordinal_cols = data['ordinal_cols']
    feature_names = data['feature_names']
except FileNotFoundError:
    st.error("Model file 'ibm_hr_model.pkl' not found. Please run the notebook to generate it.")
    st.stop()

# Load dataset for dropdown options
@st.cache_data
def load_data():
    df = pd.read_csv('ibm.csv')
    return df

try:
    df_raw = load_data()
except FileNotFoundError:
    st.error("Dataset 'ibm.csv' not found. Please ensure it is in the same directory.")
    st.stop()

# Title and Description
st.title("📊 IBM HR Analytics: Employee Attrition Prediction")
st.markdown("""
This application predicts the likelihood of an employee leaving the organization (Attrition).
Adjust the employee details in the sidebar or main panel to get a prediction.
""")

st.sidebar.header("Employee Profile")

# Input Form
with st.form("prediction_form"):
    st.subheader("Personal & Work Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Age", min_value=18, max_value=60, value=30)
        gender = st.selectbox("Gender", df_raw['Gender'].unique())
        marital_status = st.selectbox("Marital Status", df_raw['MaritalStatus'].unique())
        education_field = st.selectbox("Education Field", df_raw['EducationField'].unique())
        
    with col2:
        department = st.selectbox("Department", df_raw['Department'].unique())
        job_role = st.selectbox("Job Role", df_raw['JobRole'].unique())
        business_travel = st.selectbox("Business Travel", df_raw['BusinessTravel'].unique())
        over_time = st.selectbox("Over Time", df_raw['OverTime'].unique())

    with col3:
        distance_from_home = st.number_input("Distance From Home (km)", min_value=1, max_value=30, value=5)
        total_working_years = st.number_input("Total Working Years", min_value=0, max_value=40, value=10)
        years_at_company = st.number_input("Years at Company", min_value=0, max_value=40, value=5)
        years_in_current_role = st.number_input("Years in Current Role", min_value=0, max_value=20, value=2)

    st.subheader("Compensation & Satisfaction")
    col4, col5, col6 = st.columns(3)
    
    with col4:
        monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=20000, value=5000)
        percent_salary_hike = st.number_input("Percent Salary Hike", min_value=0, max_value=50, value=15)
        stock_option_level = st.selectbox("Stock Option Level", [0, 1, 2, 3])
        
    with col5:
        environment_satisfaction = st.slider("Environment Satisfaction", 1, 4, 3)
        job_satisfaction = st.slider("Job Satisfaction", 1, 4, 3)
        work_life_balance = st.slider("Work Life Balance", 1, 4, 3)
        
    with col6:
        job_involvement = st.slider("Job Involvement", 1, 4, 3)
        performance_rating = st.slider("Performance Rating", 1, 4, 3)
        relationship_satisfaction = st.slider("Relationship Satisfaction", 1, 4, 3)
        
    # Other numerical inputs that might be needed based on the dataset
    # We need to ensure we cover all columns used in training.
    # Let's add a few more that are common.
    
    st.subheader("Additional Metrics")
    col7, col8 = st.columns(2)
    with col7:
        num_companies_worked = st.number_input("Num Companies Worked", min_value=0, max_value=10, value=1)
        training_times_last_year = st.number_input("Training Times Last Year", min_value=0, max_value=6, value=2)
        years_since_last_promotion = st.number_input("Years Since Last Promotion", min_value=0, max_value=20, value=1)
        
    with col8:
        years_with_curr_manager = st.number_input("Years With Curr Manager", min_value=0, max_value=20, value=2)
        daily_rate = st.number_input("Daily Rate", min_value=100, max_value=2000, value=800)
        hourly_rate = st.number_input("Hourly Rate", min_value=30, max_value=100, value=50)
        monthly_rate = st.number_input("Monthly Rate", min_value=2000, max_value=30000, value=10000)
        
    # Education and Job Level (Ordinal)
    education = st.selectbox("Education Level", [1, 2, 3, 4, 5], format_func=lambda x: f"Level {x}")
    job_level = st.selectbox("Job Level", [1, 2, 3, 4, 5], format_func=lambda x: f"Level {x}")

    submit_button = st.form_submit_button("Predict Attrition")

if submit_button:
    # Create a dictionary of inputs
    input_data = {
        'Age': age,
        'DailyRate': daily_rate,
        'DistanceFromHome': distance_from_home,
        'Education': education,
        'EnvironmentSatisfaction': environment_satisfaction,
        'Gender': gender,
        'HourlyRate': hourly_rate,
        'JobInvolvement': job_involvement,
        'JobLevel': job_level,
        'JobRole': job_role,
        'JobSatisfaction': job_satisfaction,
        'MaritalStatus': marital_status,
        'MonthlyIncome': monthly_income,
        'MonthlyRate': monthly_rate,
        'NumCompaniesWorked': num_companies_worked,
        'OverTime': over_time,
        'PercentSalaryHike': percent_salary_hike,
        'PerformanceRating': performance_rating,
        'RelationshipSatisfaction': relationship_satisfaction,
        'StockOptionLevel': stock_option_level,
        'TotalWorkingYears': total_working_years,
        'TrainingTimesLastYear': training_times_last_year,
        'WorkLifeBalance': work_life_balance,
        'YearsAtCompany': years_at_company,
        'YearsInCurrentRole': years_in_current_role,
        'YearsSinceLastPromotion': years_since_last_promotion,
        'YearsWithCurrManager': years_with_curr_manager,
        'BusinessTravel': business_travel,
        'Department': department,
        'EducationField': education_field
    }

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    # 1. Ordinal Encoding
    input_df[ordinal_cols] = ordinal_encoder.transform(input_df[ordinal_cols])

    # 2. One-Hot Encoding
    # We use get_dummies on the categorical columns
    # Note: We must ensure we use the same columns as training
    categorical_cols = ['Department','JobRole','BusinessTravel','MaritalStatus','EducationField','Gender','OverTime']
    input_df = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)

    # 3. Align with Training Features
    # Reindex ensures all columns from training exist in input, filling missing with 0
    input_df = input_df.reindex(columns=feature_names, fill_value=0)

    # 4. Scaling
    input_scaled = scaler.transform(input_df)

    # 5. Prediction
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")
    st.subheader("Prediction Result")
    
    if prediction[0] == 1:
        st.error(f"⚠️ High Risk of Attrition (Probability: {probability:.2%})")
        st.write("The model predicts that this employee is likely to leave.")
    else:
        st.success(f"✅ Low Risk of Attrition (Probability: {probability:.2%})")
        st.write("The model predicts that this employee is likely to stay.")
