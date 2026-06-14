import streamlit as st
import joblib
import numpy as np

model = joblib.load("titanic_model.pkl")
scaler = joblib.load("scalerT.pkl")
st.title('🚢 Titanic survival predication')
st.subheader('Machine Learning Powered System')
st.image('Titanicpic.jpg')
st.markdown("---")
st.markdown("""
## About the Project

This application predicts whether a passenger
would survive the Titanic disaster using a
Machine Learning model trained on the Kaggle
Titanic dataset.

Fill in the passenger details below and click
**Predict Survival** to see the result.
""")
st.header("Passenger Information")
col1,col2=st.columns(2)

with col1:
    age=st.number_input('Age',min_value=0,max_value=100,value=25)
    fare=st.number_input('Fare',min_value=0.0,value=50.0)
    sibsp=st.number_input('Siblings/Spouses',min_value=0,value=0)

with col2:
    gender=st.selectbox('Gender',['Female','Male'])
    pclass=st.selectbox('Passenger Class',[1,2,3])
    parch=st.number_input('Parents/Children',min_value=0,value=0)

embarked = st.selectbox(
    "Embarked",
    ["Southampton (S)", "Cherbourg (C)", "Queenstown (Q)"])

if st.button(" Predict Survival"):

    if gender == "Male":
        sex = 0
    else:
        sex = 1

    embarked_S = 1 if embarked == "Southampton (S)" else 0
    embarked_C = 1 if embarked == "Cherbourg (C)" else 0


    input_data = np.array([[pclass,sex,age,sibsp,parch,fare,embarked_S, embarked_C]], dtype=float)

    input_data_scaled = input_data.copy()

    input_data_scaled[:, :5] = scaler.transform(input_data[:, :5])

    input_data = input_data_scaled
    st.write("Input shape:", input_data.shape)
    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)

    confidence = np.max(probability) * 100
    st.markdown("---")

    st.subheader("📊 Prediction Result")

    if prediction[0] == 1:
        st.success("🟢 Passenger is likely to Survive")
    else:
        st.error("🔴 Passenger is unlikely to Survive")

    st.write(f"### Confidence: {confidence:.2f}%")

st.markdown("---")

st.subheader(" Model Information")

st.write("✔ Dataset : Kaggle Titanic Dataset")
st.write("✔ Algorithm : Random Forest Classifier")
st.write("✔ Cross Validation Score : 81%")
st.write("✔ Test Accuracy : 82%")

st.markdown("---")

st.subheader("Developer")

st.write("Apurba Choudhary")
st.write("B.Tech ECSE")
st.write("KIIT University")

st.markdown("GitHub")
st.write("https://github.com/Apurba815")