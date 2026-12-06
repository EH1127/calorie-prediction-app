import streamlit as st
import pandas as pd
import joblib

# 保存済みモデルと列順を読み込み
saved = joblib.load('calories_model.pkl')
model = saved['model']
columns = saved['columns']

st.title("Calorie Prediction App")
st.caption("* This app shows an estimated value based on the training data, not guarantee actual calorie consumption.")

# 7つの特徴量の入力欄（female=0, male=1 で変換）
gender_label = st.selectbox("Gender", ["female", "male"])
gender = 0 if gender_label == "female" else 1
age = st.number_input("Age", min_value=1, max_value=120, value=28)
height = st.number_input("Height (cm)", min_value=100.0, max_value=250.0, value=167.0)
weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=65.0)
duration = st.number_input("Duration (minutes)", min_value=1.0, max_value=300.0, value=30.0)
heart_rate = st.number_input("Heart_Rate (bpm)", min_value=40.0, max_value=220.0, value=120.0)
body_temp = st.number_input("Body_Temp (℃)", min_value=35.0, max_value=42.0, value=38.5)

if st.button("Predict Calorie Consumption"):
    # 学習時と全く同じ列順のDataFrameを作成してズレを防止
    input_df = pd.DataFrame([{
        'Gender': gender,
        'Age': age,
        'Height': height,
        'Weight': weight,
        'Duration': duration,
        'Heart_Rate': heart_rate,
        'Body_Temp': body_temp
    }])[columns]

    pred = model.predict(input_df)[0]
    # 線形回帰で低負荷時にマイナス値が出るのを防ぐため0で下限クリップ
    calories = max(0.0, float(pred))

    st.success(f"Estimated Calorie Consumption: **{calories:.1f} kcal**")