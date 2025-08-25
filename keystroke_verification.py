import streamlit as st
import pickle
import time
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Function to load pickled keystroke dynamics data
def load_pickle_data(pickle_file_path):
    with open(pickle_file_path, 'rb') as file:
        keystroke_data = pickle.load(file)
    return keystroke_data

# Function to calculate keystroke dynamics (e.g., hold time, interval between keys)
def get_keystroke_dynamics(text):
    keystroke_times = []
    last_time = time.time()
    
    # Record keystroke dynamics
    for char in text:
        key_down_time = time.time()
        key_duration = key_down_time - last_time  # Time between key press
        keystroke_times.append(key_duration)
        last_time = key_down_time
    
    return np.array(keystroke_times)

# Function to compare keystroke dynamics (e.g., cosine similarity)
def compare_keystroke_dynamics(user_data, genuine_data):
    # Reshaping data for comparison
    user_data = user_data.reshape(1, -1)
    genuine_data = genuine_data.reshape(1, -1)
    
    # Compute cosine similarity between user data and genuine data
    similarity_score = cosine_similarity(user_data, genuine_data)
    return similarity_score[0][0]

# Main Streamlit app
st.title("Keystroke Dynamics Verification")

# Load genuine keystroke data from pickle file
pickle_file_path = 'path/to/keystroke_data.pkl'  # Set path to your pickle file
genuine_data = load_pickle_data(pickle_file_path)

# Let the user input text (should be "greyc laboratory" or something similar)
user_input = st.text_input("Type 'greyc laboratory' to verify your identity:")

if user_input:
    # Capture the keystroke dynamics of the user input
    user_keystrokes = get_keystroke_dynamics(user_input)
    
    # Assuming the genuine data contains a stored set of dynamics for 'greyc laboratory'
    # Here, we're using cosine similarity as an example
    similarity_score = compare_keystroke_dynamics(user_keystrokes, genuine_data)
    
    # Define a threshold for classification (e.g., 0.8 similarity means 'genuine')
    threshold = 0.8
    if similarity_score >= threshold:
        st.success("Identity Verified: Genuine User")
    else:
        st.error("Verification Failed: Imposter detected")

