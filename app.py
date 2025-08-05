# -*- coding: utf-8 -*-
"""
Created on Tue Aug  5 14:21:25 2025

@author: alokr
"""

# app.py

import streamlit as st
import numpy as np
import joblib
from sklearn.datasets import load_iris

# Load the model and class names
model = joblib.load('iris_model.pkl')
iris = load_iris()
class_names = iris.target_names

st.title("Iris Flower Species Prediction")

# User inputs
sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.4)
sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.4)
petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 1.3)
petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 0.2)

# Prediction
if st.button("Predict"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)
    st.success(f"The predicted species is: {class_names[prediction[0]]}")
