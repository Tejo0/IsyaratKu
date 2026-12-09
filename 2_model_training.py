import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns

# --- Configuration ---
DATA_PATH = os.path.join('MP_Data')
sequence_length = 30

# --- Auto-detect actions from folder names ---
try:
    actions = np.array(sorted([d for d in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, d))]))
    if len(actions) < 2:
        print("Error: Need at least 2 actions (folders) in MP_Data to train.")
        exit()
    print(f"Actions detected: {actions}")
except FileNotFoundError:
    print(f"Error: The folder '{DATA_PATH}' was not found. Please create it and collect data first.")
    exit()

# --- 1. Load Data and Create Labels ---
label_map = {label: num for num, label in enumerate(actions)}
sequences, labels = [], []
for action in actions:
    sequence_folders = [entry.name for entry in os.scandir(os.path.join(DATA_PATH, action)) if entry.is_dir()]
    for sequence in sequence_folders:
        window = []
        # Ensure frames are loaded in the correct order
        frame_files = sorted([f for f in os.listdir(os.path.join(DATA_PATH, action, sequence)) if f.endswith('.npy')], key=lambda x: int(os.path.splitext(x)[0]))

        if len(frame_files) == sequence_length:
            for frame_name in frame_files:
                res = np.load(os.path.join(DATA_PATH, action, sequence, frame_name))
                window.append(res)
            sequences.append(window)
            labels.append(label_map[action])
        else:
            print(f"Skipping sequence {sequence} for '{action}': Found {len(frame_files)} frames, expected {sequence_length}.")

if not sequences:
    print("Error: No valid sequences were loaded. Check your data folders.")
    exit()

print(f"\nData Loaded. Total valid sequences: {len(sequences)}")

# --- 2. Prepare Data for Training ---
X = np.array(sequences)
y = to_categorical(labels, num_classes=len(actions)).astype(int)
# Increased test size for better validation and added stratification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

print("Data prepared. Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# --- 3. Build the Improved LSTM Model ---
model = Sequential()
# Input shape is now (30, 126) for 30 frames and 126 keypoints (LH+RH)
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(sequence_length, 126)))
model.add(Dropout(0.2)) # Add dropout to prevent overfitting
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(Dropout(0.2)) # Add dropout
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
model.summary()

# --- 4. Train the Model with Early Stopping ---
print("\n--- Starting Model Training ---")
# This will stop training if validation loss doesn't improve and will keep the best model weights
early_stopper = EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True)

# Simpan riwayat pelatihan ke dalam variabel 'history'
history = model.fit(X_train, y_train, epochs=250, validation_data=(X_test, y_test), callbacks=[early_stopper])

# --- 5. Save the Model ---
model.save('action.h5')
print("\n--- Model Training Complete. Model saved as action.h5 ---")

# --- 6. Evaluation ---
print("\n--- Evaluating Model Performance ---")
yhat = model.predict(X_test)
ytrue = np.argmax(y_test, axis=1).tolist()
yhat = np.argmax(yhat, axis=1).tolist()

print("Accuracy Score:", accuracy_score(ytrue, yhat))

# --- 7. Plotting Visualizations ---

# Plot Grafik Akurasi dan Loss
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(history.history['categorical_accuracy'], label='Training Accuracy')
plt.plot(history.history['val_categorical_accuracy'], label='Validation Accuracy')
plt.title('Grafik Akurasi Model')
plt.xlabel('Epoch')
plt.ylabel('Akurasi')
plt.legend(loc='lower right')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Grafik Loss Model')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(loc='upper right')
plt.tight_layout()

# Plot Confusion Matrix
cm = confusion_matrix(ytrue, yhat)
fig, ax = plt.subplots(figsize=(12, 10)) # Membuat figure baru untuk confusion matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=actions, yticklabels=actions, ax=ax)
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix')
plt.tight_layout()

# Tampilkan semua plot
plt.show()