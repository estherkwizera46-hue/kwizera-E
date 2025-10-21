import pickle
import pandas as pd 
import numpy as np
import streamlit as st

# Load the trained model
loaded_model = pickle.load(open('C:/Users/user/Desktop/My dataset/weight_data.sav', 'rb'))

# Create new data (input features only)
new_data = pd.DataFrame([
    {'Gender': 1, 'Age': 25, 'Height (m)': 1.75},
    {'Gender': 0, 'Age': 30, 'Height (m)': 1.68},
    {'Gender': 1, 'Age': 22, 'Height (m)': 1.82},
    {'Gender': 0, 'Age': 28, 'Height (m)': 1.60},
    {'Gender': 1, 'Age': 35, 'Height (m)': 1.78}
])

# Predict using your trained model
new_predicted_weight = loaded_model.predict(new_data)

# Print the results
print('Predicted Weights:', new_predicted_weight)