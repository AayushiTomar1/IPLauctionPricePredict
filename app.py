import streamlit as st
import pickle
import numpy as np

# Load the trained models
with open("ipl_models.pkl", "rb") as f:
    models = pickle.load(f)

# Define feature sets
batting_features = ['Matches', 'Batting Average', 'Recent_Form', 'Batting Strike Rate', 'Years_Active', 'Is_Allrounder', 'Base Price']
bowling_features = ['Matches', 'Bowling Average', 'Economy', 'Wickets', 'Years_Active', 'Is_Allrounder', 'Base Price']
combined_features = ['Matches', 'Batting Average', 'Bowling Average', 'Economy', 'Wickets', 'Years_Active', 'Is_Allrounder', 'Recent_Form', 'Batting Strike Rate', 'Base Price']

# Streamlit UI
st.title("IPL Player Price Predictor")
st.write("Select a model and input player features to predict the sold price.")

# Model selection
model_choice = st.selectbox("Choose a model", ["Batting", "Bowling", "Combined"])

# Map model choice to actual model and features
model_map = {
    "Batting": ("batting_model", batting_features),
    "Bowling": ("bowling_model", bowling_features),
    "Combined": ("combined_model", combined_features)
}

model_key, features = model_map[model_choice]
selected_model = models[model_key]

# Input fields
st.subheader("Enter Player Features:")
user_input = []
for feature in features:
    value = st.number_input(f"{feature}", value=0.0)
    user_input.append(value)

# Predict
if st.button("Predict Sold Price"):
    input_array = np.array(user_input).reshape(1, -1)
    log_price = selected_model.predict(input_array)[0]
    predicted_price = np.exp(log_price)
    st.success(f"Predicted Sold Price: ₹{predicted_price:.2f} Crores")