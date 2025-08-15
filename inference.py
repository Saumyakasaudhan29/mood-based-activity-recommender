import numpy as np
import librosa
from keras.models import load_model
import pickle

# Load the trained model
model = load_model("emotion_lstm_model.keras")  # Or .h5 if you're using that

# Load the saved LabelEncoder
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# Function to extract MFCC features from a new audio file
def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, duration=3, offset=0.5)
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        mfccs_processed = np.mean(mfccs.T, axis=0)  # Shape: (40,)
        return mfccs_processed
    except Exception as e:
        print("Error while processing audio file:", e)
        return None

# Load and preprocess a new audio file
file_path = "E:\\New folder (2)\\MoodBasedActivityRecommender\\data\\ravdness\\Actor_01\\03-01-01-01-01-01-01.wav"  # 🔁 Replace this with your actual test audio file path
features = extract_features(file_path)

if features is not None:
    # Reshape input for LSTM: (1 sample, 40 timesteps, 1 feature)
    features = features.reshape(1, 40, 1)

    # Predict
    prediction = model.predict(features)
    predicted_label_index = np.argmax(prediction)
    predicted_emotion = label_encoder.inverse_transform([predicted_label_index])[0]

    print(f"Predicted Emotion: {predicted_emotion}")
else:
    print("Failed to extract features from the audio file.")


# Inside inference.py (after predicted_emotion is printed)

emotion_to_activity = {
    'happy': 'Listen to upbeat music 🎶 or go for a walk 🚶‍♂️',
    'calm': 'Try meditation 🧘 or read a book 📖',
    'sad': 'Watch a comedy movie 🎬 or talk to a friend ☎️',
    'angry': 'Do breathing exercises 😤 or take a break ⏸️',
    'fearful': 'Try journaling 📝 or grounding techniques 🌱',
    'disgust': 'Clean your space 🧼 or listen to soothing music 🎵',
    'surprised': 'Explore something new 🌍 or note your thoughts 🧠',
    'neutral': 'Carry on with your routine or take a small break 🧘',
}

# Get recommended activity
activity = emotion_to_activity.get(predicted_emotion, "No activity suggestion available.")
print(f"Recommended Activity: {activity}")


