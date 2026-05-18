import os
import numpy as np
import pandas as pd
import librosa
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import entropy
from sklearn.model_selection import train_test_split
import tensorflow as tf
import matplotlib.pyplot as plt
from tqdm import tqdm
from warnings import filterwarnings

# Suppress warnings for a cleaner output
filterwarnings(action='ignore')

# Define a feature extraction function for RMS (Root Mean Square Energy)
def audio_to_rms(audio_file, duration=10):
    try:
        audio, sample_rate = librosa.load(audio_file, sr=22050, duration=duration)
        rms = librosa.feature.rms(y=audio)
        return np.mean(rms, axis=1)
    except Exception as e:
        print(f"Error loading {audio_file} for RMS: {e}")
        return None

# Shannon Entropy Function for Audio
def calculate_shannon_entropy(signal):
    hist, bin_edges = np.histogram(signal, bins=100, density=True)
    hist = hist[hist > 0]  # Remove zero entries for log operation
    return entropy(hist)

# Feature extraction pipeline for non-auditory methods
def extract_non_auditory_features(audio_file):
    try:
        # Load the audio file
        audio, _ = librosa.load(audio_file, sr=22050, duration=10)
        rms = audio_to_rms(audio_file)  # RMS energy
        entropy_val = calculate_shannon_entropy(audio)  # Shannon entropy

        # Aggregate features
        if rms is not None:
            return [rms[0], entropy_val]  # Flatten RMS, include entropy
        return None
    except Exception as e:
        print(f"Error processing {audio_file}: {e}")
        return None

# Directory setup for audio files
directory = 'D:/Projects/Bird_Song_Project/Voice of Birds'

# Initialize a list to hold features and labels
non_auditory_features = []

# Count the total number of files
total_files = sum(len(files) for _, _, files in os.walk(directory))

# Feature extraction loop
with tqdm(total=total_files, desc='Processing files') as pbar:
    for target_class in os.listdir(directory):
        target_class_path = os.path.join(directory, target_class)
        if os.path.isdir(target_class_path):
            for audio_file in os.listdir(target_class_path):
                audio_path = os.path.join(target_class_path, audio_file)
                if audio_file.endswith(('.mp3', '.wav')) and os.path.getsize(audio_path) <= 10 * 1024 * 1024:
                    features = extract_non_auditory_features(audio_path)
                    if features:
                        non_auditory_features.append([*features, target_class])
                    pbar.update(1)

# Create DataFrame
non_auditory_df = pd.DataFrame(non_auditory_features, columns=['RMS', 'Shannon_Entropy', 'class'])
non_auditory_df['target'] = LabelEncoder().fit_transform(non_auditory_df['class'])

# Prepare RMS and Shannon Entropy Features
X_rms = non_auditory_df[['RMS']].values
X_entropy = non_auditory_df[['Shannon_Entropy']].values
y = non_auditory_df['target'].values

# Reshape for CNN input
X_rms = X_rms.reshape(X_rms.shape[0], 1, 1)
X_entropy = X_entropy.reshape(X_entropy.shape[0], 1, 1)

# Train-test split
X_train_rms, X_test_rms, y_train, y_test = train_test_split(X_rms, y, test_size=0.2, random_state=42)
X_train_entropy, X_test_entropy, _, _ = train_test_split(X_entropy, y, test_size=0.2, random_state=42)

# CNN Model Definition
def build_simple_cnn(input_shape, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(filters=32, kernel_size=1, activation='relu', input_shape=input_shape),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# Number of unique classes
num_classes = len(np.unique(y))

# Train RMS Model
print("Training RMS Model...")
model_rms = build_simple_cnn((1, 1), num_classes)
history_rms = model_rms.fit(X_train_rms, y_train, validation_data=(X_test_rms, y_test), epochs=50, batch_size=32)
test_loss_rms, test_acc_rms = model_rms.evaluate(X_test_rms, y_test)
print(f"Test Accuracy (RMS): {test_acc_rms:.4f}")

# Train Shannon Entropy Model
print("Training Shannon Entropy Model...")
model_entropy = build_simple_cnn((1, 1), num_classes)
history_entropy = model_entropy.fit(X_train_entropy, y_train, validation_data=(X_test_entropy, y_test), epochs=50, batch_size=32)
test_loss_entropy, test_acc_entropy = model_entropy.evaluate(X_test_entropy, y_test)
print(f"Test Accuracy (Shannon Entropy): {test_acc_entropy:.4f}")

# Plot Training Accuracy for Both Models
plt.figure(figsize=(10, 6))
plt.plot(history_rms.history['accuracy'], label='RMS Train Accuracy')
plt.plot(history_rms.history['val_accuracy'], label='RMS Validation Accuracy')
plt.plot(history_entropy.history['accuracy'], label='Entropy Train Accuracy')
plt.plot(history_entropy.history['val_accuracy'], label='Entropy Validation Accuracy')
plt.title('Training and Validation Accuracy for RMS and Shannon Entropy Models')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.show()
