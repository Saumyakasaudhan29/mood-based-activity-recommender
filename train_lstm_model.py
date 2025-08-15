import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout, Masking

# Load the preprocessed data
df = pd.read_csv("ravdess_features.csv")

# Separate features and labels
X = df.drop("label", axis=1).values
y = df["label"].values

# Encode emotion labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_onehot = to_categorical(y_encoded)

# Reshape features for LSTM: (samples, timesteps, features)
# Since MFCCs were averaged, we reshape to (samples, 40, 1)
X = X.reshape(X.shape[0], X.shape[1], 1)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=42)

model = Sequential()
model.add(Masking(mask_value=0., input_shape=(40, 1)))
model.add(LSTM(128, return_sequences=False))
model.add(Dropout(0.3))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(y_onehot.shape[1], activation='softmax'))  # Output layer for classification

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

model.summary()

history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=50, batch_size=32)

loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# Step 5: Evaluate
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# Step 6: Save the trained model
model.save("emotion_lstm_model.h5")
model.save("emotion_lstm_model.keras")   # Recommended format
print("Model saved as emotion_lstm_model.h5 and emotion_lstm_model.keras")


import pickle

# Save the label encoder
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

