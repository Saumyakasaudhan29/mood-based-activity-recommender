# train_activity_model.py


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
import pickle

# Load dataset
data = pd.read_csv('activity_recommendation_dataset.csv')

# Clean column names
data.columns = data.columns.str.strip().str.lower()

# Print for verification
print("Cleaned Columns:", data.columns.tolist())

# Encode categorical variables
le_gender = LabelEncoder()
le_day = LabelEncoder()
le_time = LabelEncoder()
le_emotion = LabelEncoder()
le_activity = LabelEncoder()

data['gender_enc'] = le_gender.fit_transform(data['gender'])
data['day_of_week_enc'] = le_day.fit_transform(data['day_of_week'])
data['time_of_day_enc'] = le_time.fit_transform(data['time_of_day'])
data['emotion_enc'] = le_emotion.fit_transform(data['emotion'])
data['activity_enc'] = le_activity.fit_transform(data['activity_suggested'])

# Convert age to group
def group_age(age):
    if age < 20:
        return 0
    elif age < 30:
        return 1
    elif age < 40:
        return 2
    else:
        return 3

data['age_group'] = data['age'].apply(group_age)

# Prepare features and labels
X = data[['gender_enc', 'day_of_week_enc', 'time_of_day_enc', 'age_group', 'emotion_enc']].values
y = to_categorical(data['activity_enc'].values)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Reshape input for LSTM
X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

# Build LSTM model
model = Sequential()
model.add(Input(shape=(X_train.shape[1], X_train.shape[2])))
model.add(LSTM(128, return_sequences=True))
model.add(Dropout(0.3))
model.add(LSTM(64))
model.add(Dense(64, activation='relu'))
model.add(Dense(y.shape[1], activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# Train model with early stopping
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

# Save model in recommended format
model.save('activity_model.keras')

# Save encoders
with open('gender_encoder.pkl', 'wb') as f:
    pickle.dump(le_gender, f)

with open('day_encoder.pkl', 'wb') as f:
    pickle.dump(le_day, f)

with open('time_encoder.pkl', 'wb') as f:
    pickle.dump(le_time, f)

with open('emotion_encoder.pkl', 'wb') as f:
    pickle.dump(le_emotion, f)

with open('activity_encoder.pkl', 'wb') as f:
    pickle.dump(le_activity, f)






# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense, Dropout
# from tensorflow.keras.utils import to_categorical
# import pickle

# # Load the dataset
# data = pd.read_csv('activity_recommendation_dataset.csv')

# # Clean column names
# data.columns = data.columns.str.strip().str.lower()  # remove spaces and lowercase

# # Print column names for debugging
# print("Cleaned Columns:", data.columns.tolist())

# # Check required columns
# required_cols = ['gender', 'day_of_week', 'time_of_day', 'age', 'activity_suggested']
# missing_cols = [col for col in required_cols if col not in data.columns]
# if missing_cols:
#     raise ValueError(f"Missing columns in dataset: {missing_cols}")

# # Encode categorical variables
# le_gender = LabelEncoder()
# le_day = LabelEncoder()
# le_time = LabelEncoder()
# le_activity = LabelEncoder()

# data['gender_enc'] = le_gender.fit_transform(data['gender'])
# data['day_of_week_enc'] = le_day.fit_transform(data['day_of_week'])
# data['time_of_day_enc'] = le_time.fit_transform(data['time_of_day'])

# # Convert age to groups
# def group_age(age):
#     if age < 20:
#         return 0
#     elif age < 30:
#         return 1
#     elif age < 40:
#         return 2
#     else:
#         return 3

# data['age_group'] = data['age'].apply(group_age)

# # Encode activity labels
# data['activity_enc'] = le_activity.fit_transform(data['activity_suggested'])

# # Prepare features and labels
# X = data[['gender_enc', 'day_of_week_enc', 'time_of_day_enc', 'age_group']].values
# y = to_categorical(data['activity_enc'].values)

# # Split data
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # Reshape input for LSTM
# X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
# X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

# # Build the LSTM model
# model = Sequential()
# model.add(LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2])))
# model.add(Dropout(0.3))
# model.add(Dense(64, activation='relu'))
# model.add(Dense(y.shape[1], activation='softmax'))

# model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
# model.summary()

# # Train the model
# model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# # Save the model
# model.save('activity_model.h5')

# # Save encoders
# with open('gender_encoder.pkl', 'wb') as f:
#     pickle.dump(le_gender, f)

# with open('day_encoder.pkl', 'wb') as f:
#     pickle.dump(le_day, f)

# with open('time_encoder.pkl', 'wb') as f:
#     pickle.dump(le_time, f)

# with open('activity_encoder.pkl', 'wb') as f:
#     pickle.dump(le_activity, f)










# train_activity_model.py

# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense, Dropout
# from tensorflow.keras.utils import to_categorical
# import pickle

# # Load the dataset
# data = pd.read_csv('activity_recommendation_dataset.csv')
# # Clean column names
# data.columns = data.columns.str.strip().str.lower()  # remove spaces and lowercase everything
# # Clean column names
# data.columns = data.columns.str.strip().str.lower()

# # Print column names for debug
# print("Cleaned Columns:", data.columns.tolist())


# # Encode categorical variables
# le_gender = LabelEncoder()
# le_day = LabelEncoder()
# le_time = LabelEncoder()
# #le_emotion = LabelEncoder()
# le_activity = LabelEncoder()

# data['gender_enc'] = le_gender.fit_transform(data['gender'])
# data['day_of_week_enc'] = le_day.fit_transform(data['day_of_week'])
# data['time_of_day_enc'] = le_time.fit_transform(data['time_of_day'])

# # Convert age to groups
# def group_age(age):
#     if age < 20:
#         return 0
#     elif age < 30:
#         return 1
#     elif age < 40:
#         return 2
#     else:
#         return 3

# data['age_group'] = data['age'].apply(group_age)
# # data['emotion_enc'] = le_emotion.fit_transform(data['emotion'])
# data['activity_enc'] = le_activity.fit_transform(data['activity_suggested'])

# # Prepare features and labels
# X = data[['gender_enc', 'day_of_week_enc', 'time_of_day_enc', 'age_group', 'emotion_enc']].values
# y = to_categorical(data['activity_enc'].values)

# # Split data
# from sklearn.model_selection import train_test_split
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # Reshape input for LSTM
# X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
# X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

# # Build the LSTM model
# model = Sequential()
# model.add(LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2])))
# model.add(Dropout(0.3))
# model.add(Dense(64, activation='relu'))
# model.add(Dense(y.shape[1], activation='softmax'))

# model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
# model.summary()

# # Train the model
# model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# # Save the model
# model.save('activity_model.h5')

# # Save encoders
# with open('gender_encoder.pkl', 'wb') as f:
#     pickle.dump(le_gender, f)

# with open('day_encoder.pkl', 'wb') as f:
#     pickle.dump(le_day, f)

# with open('time_encoder.pkl', 'wb') as f:
#     pickle.dump(le_time, f)

# #with open('emotion_encoder.pkl', 'wb') as f:
#     pickle.dump(le_emotion, f)

# with open('activity_encoder.pkl', 'wb') as f:
#     pickle.dump(le_activity, f)
