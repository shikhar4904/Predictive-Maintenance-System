import numpy as np
import pandas as pd
from scipy.fft import fft
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder



# STEP 1: LOAD DATASET

npz_path = "data/CWRU_48k_load_1_CNN_data.npz"

data = np.load(npz_path)

X = data['data']
y = data['labels']

print(f"Dataset shape: {X.shape}")
print(f"Labels shape: {y.shape}")



# STEP 2: CONVERT 32x32 MATRICES TO 1D SIGNALS

# Each sample is currently 32x32 - Flatten to 1D vibration signal of length 1024

signals = X.reshape(X.shape[0], -1)

print(f"Converted signal shape: {signals.shape}")



# STEP 3: TIME DOMAIN FEATURES

def extract_time_domain_features(signal_data):
    features = {}

    features['rms'] = np.sqrt(np.mean(signal_data ** 2))
    features['peak'] = np.max(np.abs(signal_data))
    features['peak_to_peak'] = np.max(signal_data) - np.min(signal_data)
    features['mean'] = np.mean(signal_data)
    features['std'] = np.std(signal_data)
    features['variance'] = np.var(signal_data)

    features['kurtosis'] = pd.Series(signal_data).kurtosis()
    features['skewness'] = pd.Series(signal_data).skew()

    features['crest_factor'] = (
        features['peak'] / (features['rms'] + 1e-10)
    )

    features['impulse_factor'] = (
        features['peak'] /
        (np.mean(np.abs(signal_data)) + 1e-10)
    )

    features['clearance_factor'] = (
        features['peak'] /
        (np.mean(np.sqrt(np.abs(signal_data))) ** 2 + 1e-10)
    )

    features['shape_factor'] = (
        features['rms'] /
        (np.mean(np.abs(signal_data)) + 1e-10)
    )

    return features



# STEP 4: FREQUENCY DOMAIN FEATURES

def extract_frequency_domain_features(signal_data, sampling_rate=48000):
    features = {}

    # FFT
    fft_values = np.abs(fft(signal_data))
    freqs = np.fft.fftfreq(len(signal_data), 1 / sampling_rate)

    # Positive frequencies only
    fft_values = fft_values[:len(fft_values)//2]
    freqs = freqs[:len(freqs)//2]

    # Basic spectral features
    features['total_energy'] = np.sum(fft_values ** 2)

    features['dominant_freq'] = freqs[np.argmax(fft_values)]

    normalized_fft = fft_values / (np.sum(fft_values) + 1e-10)

    features['spectral_entropy'] = -np.sum(
        normalized_fft * np.log2(normalized_fft + 1e-10)
    )

    # Frequency bands
    band_10_100 = np.sum(
        fft_values[(freqs >= 10) & (freqs <= 100)] ** 2
    )

    band_100_500 = np.sum(
        fft_values[(freqs >= 100) & (freqs <= 500)] ** 2
    )

    band_500_2000 = np.sum(
        fft_values[(freqs >= 500) & (freqs <= 2000)] ** 2
    )

    features['energy_band_10_100'] = band_10_100
    features['energy_band_100_500'] = band_100_500
    features['energy_band_500_2000'] = band_500_2000

    features['ratio_high_low_freq'] = (
        (band_500_2000 + 1e-10) /
        (band_10_100 + 1e-10)
    )

    return features



# STEP 5: FEATURE EXTRACTION LOOP

# 5.1

label_encoder = LabelEncoder()

encoded_labels = label_encoder.fit_transform(y)

print("\nLabel Mapping:")

for original, encoded in zip(label_encoder.classes_,
                             range(len(label_encoder.classes_))):
    print(f"{original} ---> {encoded}")


# 5.2

print("\nExtracting features...")

all_features = []

for idx, signal_data in enumerate(signals):

    if idx % 500 == 0:
        print(f"Processing sample {idx}/{len(signals)}")

    features = {}

    # Time-domain features
    time_features = extract_time_domain_features(signal_data)
    features.update(time_features)

    # Frequency-domain features
    freq_features = extract_frequency_domain_features(signal_data)
    features.update(freq_features)

    # Label
    features['label'] = encoded_labels[idx]

    all_features.append(features)



# STEP 6: CREATE FEATURE MATRIX

feature_df = pd.DataFrame(all_features)

feature_df = feature_df.sample(frac=1).reset_index(drop=True)

print("\nFeature matrix created")
print(feature_df.shape)

print("\nFeature columns:")
print(feature_df.columns.tolist())



# STEP 7: SAVE FEATURES

csv_name = "cwru_real_features.csv"

feature_df.to_csv("data/cwru_real_features.csv", index=False)

print(f"\nSaved feature dataset as: {csv_name}")



# STEP 8: BASIC EDA

print("\nClass Distribution:")
print(feature_df['label'].value_counts())

print("\nStatistical Summary:")
print(feature_df.describe())



# STEP 9: VISUALIZATION

sns.set_style("darkgrid")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# RMS distribution
feature_df.boxplot(column='rms', by='label', ax=axes[0, 0])
axes[0, 0].set_title('RMS by Class')

# Kurtosis
feature_df.boxplot(column='kurtosis', by='label', ax=axes[0, 1])
axes[0, 1].set_title('Kurtosis by Class')

# Spectral entropy
feature_df.boxplot(column='spectral_entropy', by='label', ax=axes[1, 0])
axes[1, 0].set_title('Spectral Entropy by Class')

# Frequency ratio
feature_df.boxplot(column='ratio_high_low_freq', by='label', ax=axes[1, 1])
axes[1, 1].set_title('High/Low Frequency Ratio')

plt.suptitle('')
plt.tight_layout()

plot_name = 'cwru_real_dataset_eda.png'
plt.savefig(plot_name)

print(f"Saved visualization as: {plot_name}")

print("\nPROCESS COMPLETE")
