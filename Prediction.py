import streamlit as st
import pandas as pd
import joblib
from utils import OutlierCapper


st.set_page_config(page_title="Health Risk Predictor", layout="wide")

# ---  Load  (trained with SMOTE) ---

PIPELINE_FILENAME = 'final_AdaBoost_pipeline.joblib' 
try:
    pipeline = joblib.load(PIPELINE_FILENAME)
    print("Pipeline loaded successfully.") 
except FileNotFoundError:
    st.error(f"Model pipeline file ('{PIPELINE_FILENAME}') not found. Please run `train_model.py` first to create it.")
    st.stop()
except Exception as e:
    st.error(f"An error occurred while loading the pipeline: {e}")
    st.stop()


# --- doctor-
try:
 st.sidebar.image("doctor_avatar.png", use_container_width=True)
except Exception as e:
    st.sidebar.warning(f"Could not load image: {e}")



st.title("🏥 Health Risk Prediction")
st.write("Enter your details below to predict your health risk. This app uses a trained AdaBoost model, optimized for accuracy on this dataset.")

# ---cards-

st.subheader("Biometric Details")
with st.container(border=True):
    col1, col2, col3 = st.columns(3)
    with col1:
        age_input = st.slider('Age', 18, 100, 40, key='age')
    with col2:
        weight_input = st.slider('Weight (kg)', 40.0, 150.0, 70.0, 0.1, key='weight')
    with col3:
        height_input = st.slider('Height (cm)', 120.0, 230.0, 175.0, 0.1, key='height')

st.subheader("Lifestyle Choices")
with st.container(border=True):
    col1, col2, col3 = st.columns(3)
    with col1:
        exercise_input = st.selectbox('Exercise Frequency', ['none', 'low', 'medium', 'high'], key='exercise')
    with col2:
        sleep_input = st.slider('Sleep (hours/night)', 3.0, 12.0, 7.0, 0.1, key='sleep')
    with col3:
        sugar_input = st.selectbox('Sugar Intake', ['low', 'medium', 'high'], key='sugar')
    
    col4, col5 = st.columns(2)
    with col4:
        smoking_input = st.selectbox('Do you smoke?', ['no', 'yes'], key='smoking')
    with col5:
        alcohol_input = st.selectbox('Do you consume alcohol?', ['no', 'yes'], key='alcohol')

st.subheader("Demographic Details")
with st.container(border=True):
    col1, col2 = st.columns(2)
    with col1:
        married_input = st.selectbox('Marital Status', ['no', 'yes'], key='married')
    with col2:
      
        profession_list = ['artist', 'doctor', 'driver', 'engineer', 'farmer', 'office_worker', 'student', 'teacher']
        profession_input = st.selectbox('Profession', profession_list, key='profession')

st.divider() 

# ---  Prediction Logic ---
if st.button("Predict Health Risk", type="primary"):
    # Calculate BMI (Crucial feature)
    try:
        bmi_calculated = weight_input / ((height_input / 100) ** 2)
    except ZeroDivisionError:
        st.error("Height cannot be zero.")
        st.stop() # zero case 
    
   
   
    input_data = pd.DataFrame({
        'age': [age_input],
        'weight': [weight_input],
        'height': [height_input],
        'exercise': [exercise_input],
        'sleep': [sleep_input],
        'sugar_intake': [sugar_input],
        'smoking': [smoking_input],
        'alcohol': [alcohol_input],
        'married': [married_input],
        'profession': [profession_input],
        'bmi': [bmi_calculated] 
    })
    
  

    #
    try:
        prediction = pipeline.predict(input_data)[0]
        prediction_proba = pipeline.predict_proba(input_data)[0]
        
        # Determine label based on your training mapping (0=Low, 1=High)
        risk_label = 'High Risk' if prediction == 1 else 'Low Risk' 
        probability = prediction_proba[prediction] * 100


        # Display result
        st.subheader("Prediction Result")
        if risk_label == 'High Risk':
            st.error(f'Prediction: **{risk_label}**')
            st.info(f'Confidence: {probability:.2f}%')

            # --- ACTIONABLE ADVICE  ---
            st.subheader("Actionable Advice")
            advice = """
            Your profile indicates a **high health risk**. Based on general health guidelines and the model's analysis, 
            key factors contributing to risk often include:
            
            - **Body Mass Index (BMI):** Your calculated BMI of **{:.1f}** is likely a significant factor. Maintaining a healthy BMI is crucial.
            - **Lifestyle Choices:** Factors like `exercise frequency`, `smoking habits`, and `sugar intake` heavily influence health outcomes.
            - **Age:** Risk can naturally increase with age, making healthy habits even more important.

            **Recommendation:** Consider consulting a healthcare professional for personalized advice. 
            Making positive changes in areas like diet and exercise can significantly lower health risks. 
            You can learn more about the specific factors the model prioritizes on the **'Why It Matters'** page.
            """.format(bmi_calculated) # Use .format() to insert the BMI
            st.warning(advice)

        else: # Low Risk
            st.success(f'Prediction: **{risk_label}**')
            st.info(f'Confidence: {probability:.2f}%')
            st.write(f"**Calculated BMI:** {bmi_calculated:.2f}")
            st.write("Your profile indicates a low health risk according to the model. Keep maintaining your healthy habits!")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.write("Input data that caused error:", input_data)

