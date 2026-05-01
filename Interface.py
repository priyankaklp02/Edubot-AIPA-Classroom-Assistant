import streamlit as st
import numpy as np
import json
import pickle
import random
import os
import csv
import time
import pandas as pd
from datetime import datetime
from rapidfuzz import process, fuzz

# Suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================
# PAGE CONFIG
# ==========================
st.set_page_config(page_title="Edubot Assistant", page_icon="🤖", layout="centered")

# ==========================
# SESSION STATE INIT
# ==========================
def get_time():
    return datetime.now().strftime("%H:%M")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! Ask me about AIPA course 👋",
            "time": get_time()
        }
    ]

# ==========================
# CUSTOM CSS
# ==========================
st.markdown("""
<style>
    .stApp { background-color: #0b1120; }
    [data-testid="stChatMessageContainer"] { padding-bottom: 100px; }
    .user-bubble {
        background: linear-gradient(135deg, #6c8cff, #5a7cff);
        color: white; padding: 12px 16px;
        border-radius: 15px 15px 2px 15px;
        max-width: 80%; text-align: left;
    }
    .bot-bubble {
        background: #16243d; color: #d1d5db;
        padding: 12px 16px;
        border-radius: 15px 15px 15px 2px;
        max-width: 80%; border: 1px solid #1e293b;
    }
    .time-text { font-size: 10px; opacity: 0.7; margin-bottom: 4px; }
</style>
""", unsafe_allow_html=True)

# ==========================
# LOAD ASSETS
# ==========================
# ==========================
# LOAD ASSETS (FIXED FOR CSV)
# ==========================
@st.cache_resource
def load_assets():
    model = load_model("chatbot_model.keras")
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open("label_encoder.pkl", "rb") as f:
        lbl_encoder = pickle.load(f)
    
    # Load CSV instead of JSON
    df = pd.read_csv('Content.csv')
    df['tag'] = df['tag'].ffill() # Ensure tags are filled
    return model, tokenizer, lbl_encoder, df

model, tokenizer, lbl_encoder, df = load_assets()

# Create a response dictionary from the CSV columns
responses = {}
for tag in df['tag'].unique():
    # Get all response columns (responses__001, responses__002, etc.)
    resp_cols = [col for col in df.columns if 'responses' in col]
    # Get valid responses for this specific tag
    tag_responses = df[df['tag'] == tag][resp_cols].values.flatten()
    # Filter out empty/NaN responses
    clean_responses = [r for r in tag_responses if pd.notna(r) and r != ""]
    responses[tag] = clean_responses
# ==========================
# RESPONSE LOGIC
# ==========================
def get_response(user_text):
    user_text = user_text.lower()
    sequence = tokenizer.texts_to_sequences([user_text])
    padded = pad_sequences(sequence, truncating='post', maxlen=20)
    
    prediction = model.predict(padded, verbose=0)
    tag_index = np.argmax(prediction)
    confidence = prediction[0][tag_index]
    tag = lbl_encoder.inverse_transform([tag_index])[0]

    if confidence < 0.5: # Slightly lowered threshold for better responsiveness
        return "I'm not sure. Please ask about the course, fees, or hostel."

    return random.choice(responses.get(tag, ["I'm still learning!"]))

# ==========================
# UI COMPONENTS
# ==========================
st.markdown("""
<div style="display:flex; justify-content:space-between; align-items:center;">
    <div>
        <h2 style="color:white; margin:0;">Edubot</h2>
        <p style="color:#9ca3af; margin:0;">AIPA Classroom AI Assistant</p>
    </div>
</div>
<hr style="border:1px solid #1e293b;">
""", unsafe_allow_html=True)

# Display Chat History
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"""
        <div style="display:flex; justify-content:flex-end; align-items:flex-end; margin:10px 0;">
            <div class="user-bubble">
                <div class="time-text">{msg['time']}</div>
                {msg['content']}
            </div>
            <img src="https://api.dicebear.com/7.x/initials/svg?seed=You" style="width:30px; border-radius:50%; margin-left:8px;">
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="display:flex; justify-content:flex-start; align-items:flex-end; margin:10px 0;">
            <img src="https://api.dicebear.com/7.x/bottts/svg?seed=Edubot" style="width:30px; border-radius:50%; margin-right:8px;">
            <div class="bot-bubble">
                <div class="time-text">{msg['time']}</div>
                {msg['content']}
            </div>
        </div>
        """, unsafe_allow_html=True)

# ==========================
# CHAT INPUT & BOT PROCESSING
# ==========================
if prompt := st.chat_input("Say something..."):
    # 1. Add User Message
    st.session_state.messages.append({"role": "user", "content": prompt, "time": get_time()})
    
    # 2. Display the user message immediately by re-running
    st.rerun()

# Logic to generate bot response (only runs if the last message was from user)
if st.session_state.messages[-1]["role"] == "user":
    with st.spinner(""):
        # Typing Simulation
        time.sleep(0.8) 
        
        # Get actual model response
        ans = get_response(st.session_state.messages[-1]["content"])
        
        # 3. Add Bot Message
        st.session_state.messages.append({"role": "assistant", "content": ans, "time": get_time()})
        
        # 4. Final refresh to show bot message
        st.rerun()

    
# --- NEW HELPER FUNCTION ---
def save_unrecognized_question(question):
    """Saves unknown questions to Content.csv so the bot can 'learn' later."""
    file_exists = os.path.isfile('Content.csv')
    with open('Content.csv', mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Append the question under the 'patterns' column logic
        # We leave the 'tag' and 'responses' empty for you to fill later
        writer.writerow([None, question]) 

# --- UPDATED RESPONSE LOGIC ---
def get_response(user_text):
    user_text_original = user_text # Keep original for saving if needed
    user_text = user_text.lower()
    
    # 1. Spelling Correction (Fuzzy Matching)
    all_patterns = df['patterns'].astype(str).tolist()
    closest_match = process.extractOne(user_text, all_patterns, scorer=fuzz.WR_Ratio)
    
    if closest_match and closest_match[1] > 80: 
        user_text = closest_match[0]

    # 2. Model Prediction
    sequence = tokenizer.texts_to_sequences([user_text])
    padded = pad_sequences(sequence, truncating='post', maxlen=20)
    
    prediction = model.predict(padded, verbose=0)
    tag_index = np.argmax(prediction)
    confidence = prediction[0][tag_index]
    tag = lbl_encoder.inverse_transform([tag_index])[0]

    # 3. Handle Unknown & Store in CSV
    if confidence < 0.4: 
        # Save the unknown question to the CSV file
        save_unrecognized_question(user_text_original)
        
        return ("I'm not sure about that yet, but I've noted it down to learn! "
                "Can you try asking about the course, fees, or hostel?")

    return random.choice(responses.get(tag, ["I'm still learning!"]))