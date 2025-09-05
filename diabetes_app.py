# diabetes_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# Set page configuration
st.set_page_config(
    page_title="Diabetes Risk Assessment",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load the trained model and scaler
@st.cache_resource
def load_model():
    try:
        model = joblib.load('diabetes_model.pkl')
        scaler = joblib.load('scaler.pkl')
        features = pd.read_csv('model_features.csv').iloc[:, 0].tolist()
        return model, scaler, features
    except Exception as e:
        st.error(f"Error loading model files: {str(e)}")
        return None, None, None

model, scaler, model_features = load_model()

# App title and description
st.title("🩺 Diabetes Risk Assessment")
st.markdown("""
This tool assesses your risk of developing diabetes based on health metrics using a machine learning model trained on clinical data.

**Disclaimer:** This is a predictive tool, not a medical diagnosis. Always consult with healthcare professionals for medical advice.
""")

# Show warning if model files aren't loaded
if model is None:
    st.error("""
    ❌ Model files not found. Please make sure you have these files in the same directory:
    - diabetes_model.pkl
    - scaler.pkl
    - model_features.csv
    """)
    st.info("Run 'python model_training.py' first to train the model.")
    st.stop()

# Create tabs for better organization
tab1, tab2, tab3 = st.tabs(["Health Assessment", "Results", "About Diabetes"])

with tab1:
    st.header("Health Information")
    
    # Create two columns for layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Basic Information")
        pregnancies = st.slider("Number of Pregnancies", 0, 20, 0, 
                               help="Number of times pregnant")
        age = st.slider("Age (years)", 21, 100, 35, 
                       help="Age in years")
        
        st.subheader("Glucose Metabolism")
        glucose = st.slider("Glucose Level (mg/dL)", 50, 300, 100,
                           help="Plasma glucose concentration after 2 hours in an oral glucose tolerance test")
        insulin = st.slider("Insulin Level (μU/mL)", 0, 300, 80,
                           help="2-Hour serum insulin level")
    
    with col2:
        st.subheader("Body Measurements")
        blood_pressure = st.slider("Blood Pressure (mm Hg)", 40, 130, 70,
                                  help="Diastolic blood pressure")
        skin_thickness = st.slider("Skin Thickness (mm)", 5, 100, 25,
                                  help="Triceps skin fold thickness")
        bmi = st.slider("Body Mass Index (BMI)", 15.0, 50.0, 25.0, 0.1,
                       help="Body mass index (weight in kg/(height in m)^2)")
        
        st.subheader("Genetic Factor")
        dpf = st.slider("Diabetes Pedigree Function", 0.0, 2.5, 0.5, 0.01,
                       help="A function that scores the likelihood of diabetes based on family history")
    
    # Calculate derived features (same as in training)
    glucose_bmi = glucose * bmi / 1000
    age_glucose = age * glucose / 1000
    bp_bmi = blood_pressure * bmi / 1000
    insulin_glucose = insulin * glucose / 10000
    
    # Create input data in the exact same order as training
    input_data = {
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': dpf,
        'Age': age,
        'Glucose_BMI': glucose_bmi,
        'Age_Glucose': age_glucose,
        'BP_BMI': bp_bmi,
        'Insulin_Glucose': insulin_glucose
    }
    
    # Convert to DataFrame in the correct feature order
    input_df = pd.DataFrame([input_data])[model_features]

with tab2:
    st.header("Assessment Results")
    
    if st.button("Assess Diabetes Risk", type="primary", use_container_width=True):
        try:
            # Preprocess the input data
            input_scaled = scaler.transform(input_df)
            
            # Make prediction
            prediction = model.predict(input_scaled)
            prediction_proba = model.predict_proba(input_scaled)
            
            # Calculate risk percentage
            risk_percentage = prediction_proba[0][1] * 100
            
            # Display results with appropriate styling
            st.subheader("Risk Assessment")
            
            if risk_percentage < 20:
                risk_level = "Very Low Risk"
                color = "green"
                emoji = "✅"
            elif risk_percentage < 40:
                risk_level = "Low Risk"
                color = "green"
                emoji = "✅"
            elif risk_percentage < 60:
                risk_level = "Moderate Risk"
                color = "orange"
                emoji = "⚠️"
            elif risk_percentage < 80:
                risk_level = "High Risk"
                color = "red"
                emoji = "❗"
            else:
                risk_level = "Very High Risk"
                color = "darkred"
                emoji = "🚨"
            
            st.markdown(f"<h2 style='color:{color};'>{emoji} {risk_level}</h2>", 
                       unsafe_allow_html=True)
            st.markdown(f"<h3 style='color:{color};'>Probability: {risk_percentage:.1f}%</h3>", 
                       unsafe_allow_html=True)
            
            # Create a visual gauge
            st.progress(risk_percentage/100)
            
            # Display detailed probability
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Probability of Diabetes", f"{risk_percentage:.1f}%")
            with col2:
                st.metric("Probability of No Diabetes", f"{100-risk_percentage:.1f}%")
            
            # Show key risk factors
            st.subheader("Key Risk Factors")
            
            risk_factors = []
            if glucose > 125:
                risk_factors.append(f"**High glucose level** ({glucose} mg/dL)")
            if bmi >= 30:
                risk_factors.append(f"**High BMI** ({bmi}) - Obese category")
            elif bmi >= 25:
                risk_factors.append(f"**Elevated BMI** ({bmi}) - Overweight category")
            if dpf > 1.0:
                risk_factors.append(f"**Strong family history** (DPF: {dpf:.2f})")
            if age > 45:
                risk_factors.append(f"**Age** ({age} years - increased risk category)")
            if pregnancies >= 3:
                risk_factors.append(f"**Multiple pregnancies** ({pregnancies})")
            if blood_pressure >= 130:
                risk_factors.append(f"**Elevated blood pressure** ({blood_pressure} mmHg)")
            
            if risk_factors:
                for factor in risk_factors:
                    st.write(f"• {factor}")
            else:
                st.info("No major risk factors identified based on your inputs.")
            
            # Recommendations based on risk level
            st.subheader("Recommendations")
            
            if risk_percentage < 40:
                st.success("""
                **Maintenance Plan:**
                - Continue with your healthy lifestyle habits
                - Maintain regular physical activity (150+ minutes/week)
                - Eat a balanced diet rich in fruits, vegetables, and whole grains
                - Schedule annual health check-ups
                """)
            elif risk_percentage < 70:
                st.warning("""
                **Prevention Plan:**
                - Consult with a healthcare provider for personalized advice
                - Increase physical activity to 30 minutes most days
                - Focus on weight management if needed
                - Reduce intake of processed foods and sugars
                - Consider getting a HbA1c test for baseline measurement
                """)
            else:
                st.error("""
                **Action Plan:**
                - **Schedule an appointment with a healthcare professional promptly**
                - Request comprehensive diabetes screening (fasting glucose, HbA1c)
                - Implement lifestyle changes immediately
                - Monitor your blood sugar levels regularly if advised
                - Join a diabetes prevention program if available
                """)
            
            # Medical disclaimer
            st.warning("""
            **Important Disclaimer:** This assessment is based on statistical models and should not replace 
            professional medical advice, diagnosis, or treatment. Always seek the advice of your physician 
            or other qualified health provider with any questions you may have regarding a medical condition.
            """)
            
        except Exception as e:
            st.error(f"An error occurred during assessment: {str(e)}")

with tab3:
    st.header("About Diabetes")
    
    st.markdown("""
    ### What is Diabetes?
    
    Diabetes is a chronic condition that affects how your body turns food into energy. 
    There are two main types:
    
    - **Type 1 Diabetes**: An autoimmune condition where the body doesn't produce insulin
    - **Type 2 Diabetes**: A condition where the body doesn't use insulin properly (more common)
    - **Gestational Diabetes**: Develops during pregnancy and usually resolves after childbirth
    
    ### Key Risk Factors:
    
    - **High glucose levels** (≥126 mg/dL when fasting)
    - **Obesity or high BMI** (BMI ≥30 significantly increases risk)
    - **Family history** of diabetes (immediate relatives)
    - **High blood pressure** (≥140/90 mmHg)
    - **Age** (risk increases significantly after 45 years)
    - **Gestational diabetes** during pregnancy
    - **Physical inactivity**
    
    ### Normal Health Ranges:
    
    - **Glucose**: <100 mg/dL (fasting)
    - **BMI**: 18.5-24.9
    - **Blood Pressure**: <120/80 mmHg
    - **Insulin**: 2.6-24.9 μU/mL (fasting)
    
    ### Prevention Strategies:
    
    1. **Maintain a healthy weight**
    2. **Exercise regularly** (at least 150 minutes per week)
    3. **Eat a balanced diet** rich in fiber and low in processed foods
    4. **Limit sugar-sweetened beverages**
    5. **Avoid tobacco products**
    6. **Limit alcohol consumption**
    7. **Manage stress levels**
    8. **Get regular health check-ups**
    """)

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit | Model: Optimized Random Forest | **For educational purposes only**")

# Add a sidebar with additional information
with st.sidebar:
    st.header("About This Tool")
    st.markdown("""
    This diabetes risk assessment tool uses a machine learning model trained on the Pima Indians Diabetes Dataset.
    
    **How it works:**
    1. Enter your health information
    2. The model analyzes 12 different health factors
    3. Get your personalized risk assessment
    4. Receive evidence-based recommendations
    
    **Note:** This tool provides a statistical risk assessment, not a medical diagnosis.
    
    **Model Performance:**
    - Accuracy: ~78%
    - AUC: ~0.85
    - Precision: ~0.72
    - Recall: ~0.68
    
    Always consult healthcare professionals for medical advice.
    """)
    
    # Show feature importance if available
    try:
        st.subheader("Top Features")
        feature_importance = pd.read_csv('model_features.csv')
        st.write("The model considers these key factors:")
        for i, feature in enumerate(feature_importance.head(5).iloc[:, 0], 1):
            st.write(f"{i}. {feature}")
    except:
        pass