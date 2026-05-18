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

# Suppress warnings for cleaner output
filterwarnings(action='ignore')

# Shannon Entropy Function for Audio
def calculate_shannon_entropy(signal):
    hist, _ = np.histogram(signal, bins=100, density=True)
    hist = hist[hist > 0]  # Remove zero entries
    return entropy(hist)

# Feature extraction pipeline for Shannon Entropy
def extract_shannon_entropy(audio_file):
    try:
        # Load the audio file (10 seconds, 22.05kHz)
        audio, _ = librosa.load(audio_file, sr=22050, duration=10)
        entropy_val = calculate_shannon_entropy(audio)  # Shannon entropy
        return [entropy_val]  # Return as a list
    except Exception as e:
        print(f"Error processing {audio_file}: {e}")
        return None

# Feature extraction pipeline for PCA
def extract_pca_features(audio_file):
    try:
        audio, _ = librosa.load(audio_file, sr=22050, duration=10)
        mfcc = librosa.feature.mfcc(y=audio, sr=22050, n_mfcc=20)  # Extract MFCC features
        pca = PCA(n_components=1)
        pca_features = pca.fit_transform(mfcc.T)
        return [pca_features.mean()]  # Use the mean of PCA features
    except Exception as e:
        print(f"Error processing {audio_file}: {e}")
        return None

# Directory setup for audio files
directory = 'D:/Projects/Bird_Song_Project/Voice of Birds'
features_list = []

# Initialize tqdm progress bar
total_files = sum(len(files) for _, _, files in os.walk(directory))
with tqdm(total=total_files, desc='Processing files') as pbar:
    for target_class in os.listdir(directory):
        target_class_path = os.path.join(directory, target_class)
        if os.path.isdir(target_class_path):
            for audio_file in os.listdir(target_class_path):
                audio_path = os.path.join(target_class_path, audio_file)
                if audio_file.endswith(('.mp3', '.wav')) and os.path.getsize(audio_path) <= 10 * 1024 * 1024:
                    shannon_entropy = extract_shannon_entropy(audio_path)
                    pca_feature = extract_pca_features(audio_path)
                    if shannon_entropy and pca_feature:
                        features_list.append([*shannon_entropy, *pca_feature, target_class])
                    pbar.update(1)

# Create a DataFrame for the extracted features
df = pd.DataFrame(features_list, columns=['Shannon_Entropy', 'PCA_Feature', 'class'])

# Encode class labels
df['target'] = LabelEncoder().fit_transform(df['class'])

# Standardize features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[['Shannon_Entropy', 'PCA_Feature']])

# Prepare features and targets for training
X = scaled_features  # Use both Shannon Entropy and PCA features
y = df['target'].values  # Encoded class labels

# Reshape features for CNN input: (samples, timesteps, features)
X = X.reshape(X.shape[0], X.shape[1], 1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build a simple CNN model
def build_cnn_model(input_shape, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(filters=32, kernel_size=1, activation='relu', input_shape=input_shape),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# Model setup
input_shape = (X.shape[1], 1)
num_classes = len(np.unique(y))
model = build_cnn_model(input_shape, num_classes)

# Train the model
history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=50, batch_size=32, verbose=1)

# Plot training and validation accuracy
plt.figure(figsize=(10, 6))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.show()
