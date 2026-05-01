import json
import numpy as np
import pickle
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, GlobalAveragePooling1D
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
import os
import csv
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# 1. Load your CSV data
try:
    df = pd.read_csv('Content.csv')
except FileNotFoundError:
    print("Error: 'Content.csv' not found.")
    exit()

# 2. Clean and Prepare Data
# The CSV has empty tags for subsequent patterns of the same intent.
# We use ffill() to fill those empty tags with the previous valid tag.
df['tag'] = df['tag'].ffill()

# Drop rows where 'patterns' might be empty
df = df.dropna(subset=['patterns'])

training_sentences = df['patterns'].astype(str).tolist()
training_labels = df['tag'].astype(str).tolist()
labels = df['tag'].unique().tolist()

num_classes = len(labels)
print(f"Detected {num_classes} classes.")
print(f"Total training sentences: {len(training_sentences)}")

# 3. Encode labels
lbl_encoder = LabelEncoder()
lbl_encoder.fit(training_labels)
training_labels_encoded = lbl_encoder.transform(training_labels)

# 4. Tokenize text data
vocab_size = 1000
embedding_dim = 16
max_len = 20
oov_token = "<OOV>"

tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)
tokenizer.fit_on_texts(training_sentences)
sequences = tokenizer.texts_to_sequences(training_sentences)
padded_sequences = pad_sequences(sequences, truncating='post', maxlen=max_len)

# 5. Build the Model
model = Sequential([
    Embedding(vocab_size, embedding_dim),
    GlobalAveragePooling1D(),
    Dense(32, activation='relu'), 
    Dense(32, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(loss='sparse_categorical_crossentropy', 
              optimizer='adam', metrics=['accuracy'])

# 6. Train the Model
print("Training Edubot...")
# Increased epochs to 600 for better accuracy with 50+ tags
model.fit(padded_sequences, np.array(training_labels_encoded), epochs=600, verbose=0)
print("Training Complete.")

# 7. Save assets
# Using the modern .keras format as requested
model.save("chatbot_model.keras")

with open('tokenizer.pkl', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
    
with open('label_encoder.pkl', 'wb') as ecn_file:
    pickle.dump(lbl_encoder, ecn_file, protocol=pickle.HIGHEST_PROTOCOL)

print("Successfully saved: chatbot_model.keras, tokenizer.pkl, label_encoder.pkl")