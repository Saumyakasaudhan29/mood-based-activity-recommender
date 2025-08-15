import streamlit as st
import numpy as np
import librosa
from keras.models import load_model
import pickle

# Load the saved LSTM model
model = load_model("emotion_lstm_model.keras")

# Load the label encoder
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)


emotion_to_activity = {
    'happy': 'Listen to upbeat music 🎶 or go for a walk 🚶‍♂️',
    'calm': 'Try meditation 🧘 or read a book 📖',
    'sad': 'Watch a comedy movie 🎬 or talk to a friend ☎️',
    'angry': 'Do breathing exercises 😤 or take a break ⏸️',
    'neutral': 'Carry on with your routine or take a break 🧘',
}


# Title of the app
st.title("🎤 Speech Emotion Recognition")
st.write("Upload a .wav audio file to detect the speaker's emotion.")

# File uploader
audio_file = st.file_uploader("Choose a WAV file", type=["wav"])

if audio_file is not None:
    st.audio(audio_file, format='audio/wav')
    
    # Load audio with librosa
    audio, sr = librosa.load(audio_file, duration=3, offset=0.5)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    features = np.mean(mfccs.T, axis=0)
    features = features.reshape(1, 40, 1)

    # Make prediction
    prediction = model.predict(features)
    predicted_index = np.argmax(prediction)
    predicted_emotion = label_encoder.inverse_transform([predicted_index])[0]

     # Show predicted emotion
    st.success(f"**Predicted Emotion:** {predicted_emotion}")

    # Recommend activity
    activity = emotion_to_activity.get(predicted_emotion, "🎲 Try doing something you love!")
    st.info(f"**Recommended Activity:** {activity}")

    #st.success(f"**Predicted Emotion:** {predicted_emotion}")

   