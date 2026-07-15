import streamlit as st
import joblib
import pandas as pd

# Load models
lr = joblib.load("linear_regression.pkl")
rf = joblib.load("random_forest.pkl")
xgb = joblib.load("xgboost.pkl")

st.set_page_config(page_title="Solar Energy Prediction", layout="wide")

st.title("☀️ Solar Energy Prediction")
st.write("Compare Linear Regression, Random Forest and XGBoost")

st.sidebar.header("Input Features")

# Input fields
GHI = st.sidebar.number_input("GHI", value=500.0)
temp = st.sidebar.number_input("Temperature", value=25.0)
pressure = st.sidebar.number_input("Pressure", value=1013.0)
humidity = st.sidebar.number_input("Humidity", value=60.0)
wind_speed = st.sidebar.number_input("Wind Speed", value=3.0)
rain_1h = st.sidebar.number_input("Rain 1h", value=0.0)
snow_1h = st.sidebar.number_input("Snow 1h", value=0.0)
clouds_all = st.sidebar.number_input("Cloud Cover", value=20.0)
isSun = st.sidebar.number_input("isSun", value=1)
sunlightTime = st.sidebar.number_input("Sunlight Time", value=600)
dayLength = st.sidebar.number_input("Day Length", value=720)
ratio = st.sidebar.number_input("SunlightTime/dayLength", value=0.8)
weather_type = st.sidebar.number_input("Weather Type", value=1)
hour = st.sidebar.number_input("Hour", value=12)
month = st.sidebar.number_input("Month", value=6)
day = st.sidebar.number_input("Day", value=15)
minute = st.sidebar.number_input("Minute", value=0)
year = st.sidebar.number_input("Year", value=2017)

input_data = pd.DataFrame([[GHI,temp,pressure,humidity,wind_speed,rain_1h,
snow_1h,clouds_all,isSun,sunlightTime,dayLength,ratio,
weather_type,hour,month,day,minute,year]],
columns=[
'GHI','temp','pressure','humidity','wind_speed','rain_1h',
'snow_1h','clouds_all','isSun','sunlightTime','dayLength',
'SunlightTime/daylength','weather_type','hour','month',
'day','minute','year'
])

if st.button("Predict"):

    lr_pred = lr.predict(input_data)[0]
    rf_pred = rf.predict(input_data)[0]
    xgb_pred = xgb.predict(input_data)[0]

    st.success("Prediction Completed")

    col1,col2,col3 = st.columns(3)

    with col1:
        st.metric("Linear Regression", f"{lr_pred:.2f} Wh")

    with col2:
        st.metric("Random Forest", f"{rf_pred:.2f} Wh")

    with col3:
        st.metric("XGBoost", f"{xgb_pred:.2f} Wh")


        
