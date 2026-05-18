import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tqdm import tqdm
from warnings import filterwarnings

# Suppress warnings for a cleaner output
filterwarnings(action='ignore')


# Define audio feature extraction functions
def audio_to_mfcc(audio_file, duration=10):
    try:
        audio, sample_rate = librosa.load(audio_file, sr=22050, duration=duration)
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        return np.mean(mfccs, axis=1)
    except Exception as e:
        print(f"Error loading {audio_file} for MFCC: {e}")
        return None


def audio_to_mel_spectrogram(audio_file, duration=10):
    try:
        audio, sample_rate = librosa.load(audio_file, sr=22050, duration=duration)
        mel_spectrogram = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=128)
        mel_spectrogram_db = librosa.power_to_db(mel_spectrogram)
        return np.mean(mel_spectrogram_db, axis=1)
    except Exception as e:
        print(f"Error loading {audio_file} for Mel Spectrogram: {e}")
        return None


def audio_to_chroma(audio_file, duration=10):
    try:
        audio, sample_rate = librosa.load(audio_file, sr=22050, duration=duration)
        chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)
        return np.mean(chroma, axis=1)
    except Exception as e:
        print(f"Error loading {audio_file} for Chroma: {e}")
        return None


# Extract all three features
def extract_features(audio_file):
    mfcc = audio_to_mfcc(audio_file)
    mel_spectrogram = audio_to_mel_spectrogram(audio_file)
    chroma = audio_to_chroma(audio_file)
    if mfcc is not None and mel_spectrogram is not None and chroma is not None:
        return mfcc, mel_spectrogram, chroma
    return None


# Directory for bird sounds
directory = 'D:/Projects/Bird_Song_Project/Voice of Birds'

# Extract features
extracted_features = []
total_files = sum(len(files) for _, _, files in os.walk(directory))

with tqdm(total=total_files, desc='Processing files') as pbar:
    for target_class in os.listdir(directory):
        target_class_path = os.path.join(directory, target_class)
        if os.path.isdir(target_class_path):
            for audio_file in os.listdir(target_class_path):
                audio_path = os.path.join(target_class_path, audio_file)
                if audio_file.endswith(('.mp3', '.wav')) and os.path.getsize(audio_path) <= 10 * 1024 * 1024:
                    features = extract_features(audio_path)
                    if features:
                        extracted_features.append([*features, target_class])
                    pbar.update(1)

# Create a DataFrame for the extracted features
features_df = pd.DataFrame(extracted_features, columns=['mfcc', 'mel_spectrogram', 'chroma', 'class'])
features_df['target'] = LabelEncoder().fit_transform(features_df['class'])

# Prepare datasets for training
mfcc_features = np.array(list(features_df['mfcc'].values))
mel_spectrogram_features = np.array(list(features_df['mel_spectrogram'].values))
chroma_features = np.array(list(features_df['chroma'].values))
targets = np.array(features_df['target'].values)

# Reshape features for CNN input
mfcc_features = mfcc_features.reshape(mfcc_features.shape[0], mfcc_features.shape[1], 1)
mel_spectrogram_features = mel_spectrogram_features.reshape(mel_spectrogram_features.shape[0],
                                                            mel_spectrogram_features.shape[1], 1)
chroma_features = chroma_features.reshape(chroma_features.shape[0], chroma_features.shape[1], 1)

# Split into train, validation, and test sets
X_train_mfcc, X_temp_mfcc, y_train, y_temp = train_test_split(mfcc_features, targets, test_size=0.3, random_state=42)
X_val_mfcc, X_test_mfcc, y_val, y_test = train_test_split(X_temp_mfcc, y_temp, test_size=0.5, random_state=42)

X_train_mel, X_temp_mel, _, _ = train_test_split(mel_spectrogram_features, targets, test_size=0.3, random_state=42)
X_val_mel, X_test_mel, _, _ = train_test_split(X_temp_mel, y_temp, test_size=0.5, random_state=42)

X_train_chroma, X_temp_chroma, _, _ = train_test_split(chroma_features, targets, test_size=0.3, random_state=42)
X_val_chroma, X_test_chroma, _, _ = train_test_split(X_temp_chroma, y_temp, test_size=0.5, random_state=42)


# Define CNN model
def build_model(input_shape, output_classes=114):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv1D(filters=128, kernel_size=3, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPool1D(pool_size=2, padding='same'),
        tf.keras.layers.Conv1D(filters=256, kernel_size=3, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPool1D(pool_size=2, padding='same'),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(output_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


# Build models
input_shape_mfcc = (40, 1)
input_shape_mel = (128, 1)
input_shape_chroma = (12, 1)
model_mfcc = build_model(input_shape_mfcc)
model_mel = build_model(input_shape_mel)
model_chroma = build_model(input_shape_chroma)

# Train models
history_mfcc = model_mfcc.fit(
    X_train_mfcc, y_train,
    validation_data=(X_val_mfcc, y_val),
    epochs=10, batch_size=32, verbose=1
)
history_mel = model_mel.fit(
    X_train_mel, y_train,
    validation_data=(X_val_mel, y_val),
    epochs=10, batch_size=32, verbose=1
)
history_chroma = model_chroma.fit(
    X_train_chroma, y_train,
    validation_data=(X_val_chroma, y_val),
    epochs=10, batch_size=32, verbose=1
)

# Evaluate models
test_loss_mfcc, test_acc_mfcc = model_mfcc.evaluate(X_test_mfcc, y_test, verbose=1)
test_loss_mel, test_acc_mel = model_mel.evaluate(X_test_mel, y_test, verbose=1)
test_loss_chroma, test_acc_chroma = model_chroma.evaluate(X_test_chroma, y_test, verbose=1)

print(f"Test Accuracy (MFCC): {test_acc_mfcc}")
print(f"Test Accuracy (Mel Spectrogram): {test_acc_mel}")
print(f"Test Accuracy (Chroma): {test_acc_chroma}")

# Plot training and validation accuracy
plt.figure(figsize=(10, 4))
plt.plot(history_mfcc.history['accuracy'], label='MFCC Train Accuracy')
plt.plot(history_mfcc.history['val_accuracy'], label='MFCC Validation Accuracy')
plt.plot(history_mel.history['accuracy'], label='Mel Train Accuracy')
plt.plot(history_mel.history['val_accuracy'], label='Mel Validation Accuracy')
plt.plot(history_chroma.history['accuracy'], label='Chroma Train Accuracy')
plt.plot(history_chroma.history['val_accuracy'], label='Chroma Validation Accuracy')

plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.show()

# Calculate overall average accuracy
overall_accuracy = (test_acc_mfcc + test_acc_mel + test_acc_chroma) / 3

print(f"Overall Model Accuracy: {overall_accuracy:.4f}")



# Test phase
# Function to plot the spectrograms for Mel, MFCC, and Chroma features
def plot_spectrograms(audio_file):
    # Load the audio file
    audio, sample_rate = librosa.load(audio_file, sr=22050, duration=10)

    # Extract the features
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    mel_spectrogram = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=128)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)

    # Convert Mel Spectrogram to dB
    mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)

    # Plot the spectrograms
    plt.figure(figsize=(15, 10))

    # Plot MFCCs
    plt.subplot(3, 1, 1)
    librosa.display.specshow(mfccs, x_axis='time', sr=sample_rate, cmap='RdBu_r')
    plt.colorbar()
    plt.title("MFCCs")

    # Plot Mel Spectrogram
    plt.subplot(3, 1, 2)
    librosa.display.specshow(mel_spectrogram_db, x_axis='time', y_axis='mel', sr=sample_rate)
    plt.colorbar(format='%+2.0f dB')
    plt.title("Mel Spectrogram")

    # Plot Chroma Features
    plt.subplot(3, 1, 3)
    librosa.display.specshow(chroma, x_axis='time', y_axis='chroma', sr=sample_rate)
    plt.colorbar()
    plt.title("Chroma Features")

    plt.tight_layout()
    plt.show()


# Find the first valid audio file in the dataset
for target_class in os.listdir(directory):
    target_class_path = os.path.join(directory, target_class)
    if os.path.isdir(target_class_path):  # Ensure it is a directory
        for audio_file in os.listdir(target_class_path):
            audio_path = os.path.join(target_class_path, audio_file)
            if audio_file.endswith(('.mp3', '.wav')) and os.path.getsize(audio_path) <= 10 * 1024 * 1024:
                print(f"Visualizing features for: {audio_path}")
                plot_spectrograms(audio_path)
                break
        break
