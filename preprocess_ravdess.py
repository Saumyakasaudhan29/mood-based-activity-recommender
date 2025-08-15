import os
import librosa
import numpy as np
import pandas as pd

# Path to your RAVDESS dataset folder
DATASET_PATH = "E:\\New folder (2)\\MoodBasedActivityRecommender\\data\\ravdness"

# Emotion code to label mapping
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# List to hold features and labels
features = []
labels = []

# Function to extract MFCC features from an audio file
def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    mfccs_scaled = np.mean(mfccs.T, axis=0)
    return mfccs_scaled

# Loop through all RAVDESS files
for root, dirs, files in os.walk("E:\\New folder (2)\\MoodBasedActivityRecommender\\data\\ravdness"):
    for file in files:
        if file.endswith(".wav"):
            file_path = os.path.join(root, file)
            emotion_code = file.split("-")[2]
            emotion_label = emotion_map.get(emotion_code)
            if emotion_label:
                mfccs = extract_features(file_path)
                features.append(mfccs)
                labels.append(emotion_label)

# Convert to DataFrame
df_features = pd.DataFrame(features)
df_features['label'] = labels

# Save preprocessed data to CSV for later use
df_features.to_csv("ravdess_features.csv", index=False)
