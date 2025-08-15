# train_model.py

import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.utils import to_categorical
from keras.callbacks import ModelCheckpoint

# Set path to dataset
DATA_PATH = "dataset/"

# Label mapping (adjust according to your dataset folders)
LABELS = {"happy": 0, "sad": 1, "angry": 2}

def extract_features(file_path):
    y, sr = librosa.load(file_path, duration=3, offset=0.5)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_scaled = np.mean(mfcc.T, axis=0)
    return mfcc_scaled

features = []
labels = []

print("[INFO] Loading dataset and extracting features...")

for emotion_label in LABELS:
    folder_path = os.path.join(DATA_PATH, emotion_label)
    for file in os.listdir(folder_path):
        if file.endswith(".wav"):
            file_path = os.path.join(folder_path, file)
            try:
                data = extract_features(file_path)
                features.append(data)
                labels.append(LABELS[emotion_label])
            except Exception as e:
                print(f"Error processing {file}: {e}")

# Convert to numpy arrays
X = np.array(features)
y = to_categorical(np.array(labels))

# Reshape X for LSTM
X = X.reshape(X.shape[0], X.shape[1], 1)

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define LSTM model
model = Sequential()
model.add(LSTM(128, return_sequences=False, input_shape=(X.shape[1], 1)))
model.add(Dropout(0.3))
model.add(Dense(64, activation='relu'))
model.add(Dense(len(LABELS), activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

print("[INFO] Training model...")
model.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test))

# Save the model
model.save("model.h5")
print("[INFO] Model saved as model.h5")
