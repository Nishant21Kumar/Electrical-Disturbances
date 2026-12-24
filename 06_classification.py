# %% cell 92
import numpy as np
import pandas as pd
import pywt

combined_features = []

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]
snr_levels = [30, 20, 10, 5, 0]

rng_features = np.random.default_rng(123)

for snr in snr_levels:

    for disturbance in classes:

        clean_signal = signals[disturbance]
        signal_power = np.mean(clean_signal**2)
        noise_power = signal_power / (10**(snr/10))

        for trial in range(100):

            noise = rng_features.normal(
                0, np.sqrt(noise_power), len(clean_signal)
            )

            noisy_signal = clean_signal + noise

            # RMS features
            moving_rms = np.sqrt(
                np.convolve(
                    noisy_signal**2,
                    np.ones(50)/50,
                    mode="valid"
                )
            )

            rms = np.sqrt(np.mean(noisy_signal**2))
            peak = np.max(np.abs(noisy_signal))
            min_rms = np.min(moving_rms)
            max_rms = np.max(moving_rms)

            # Wavelet features
            coeffs = pywt.wavedec(
                noisy_signal, "db4", level=5
            )

            A5, D5, D4, D3, D2, D1 = coeffs

            energies = np.array([
                np.sum(D5**2),
                np.sum(D4**2),
                np.sum(D3**2),
                np.sum(D2**2),
                np.sum(D1**2)
            ])

            relative = energies / np.sum(energies)

            combined_features.append({
                "SNR": snr,
                "Class": disturbance,
                "RMS": rms,
                "Peak": peak,
                "Minimum Moving RMS": min_rms,
                "Maximum Moving RMS": max_rms,
                "D5 Relative": relative[0],
                "D4 Relative": relative[1],
                "D3 Relative": relative[2],
                "D2 Relative": relative[3],
                "D1 Relative": relative[4]
            })

combined_df = pd.DataFrame(combined_features)

print("Dataset shape:", combined_df.shape)
display(combined_df.head())
# %% cell 93
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# Select input features
feature_columns = [
    "RMS",
    "Peak",
    "Minimum Moving RMS",
    "Maximum Moving RMS",
    "D5 Relative",
    "D4 Relative",
    "D3 Relative",
    "D2 Relative",
    "D1 Relative"
]

X = combined_df[feature_columns]
y = combined_df["Class"]

# 80:20 stratified train-test split
X_train, X_test, y_train, y_test, snr_train, snr_test = train_test_split(
    X,
    y,
    combined_df["SNR"],
    test_size=0.20,
    random_state=42,
    stratify=combined_df["SNR"].astype(str) + "_" + y
)

# Train Random Forest
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(X_train, y_train)

# Predictions
y_pred = rf_model.predict(X_test)

# Overall accuracy
print("========== RANDOM FOREST RESULTS ==========")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Overall Accuracy:", round(accuracy_score(y_test, y_pred)*100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Accuracy at each SNR
rf_test_results = pd.DataFrame({
    "SNR": snr_test.values,
    "Actual": y_test.values,
    "Predicted": y_pred
})

rf_snr_accuracy = (
    rf_test_results
    .groupby("SNR")
    .apply(lambda group: accuracy_score(
        group["Actual"], group["Predicted"]
    ) * 100, include_groups=False)
    .reset_index(name="Accuracy (%)")
)

print("\n========== SNR-WISE ACCURACY ==========")
display(rf_snr_accuracy.round(2))
# %% cell 95
import numpy as np
import pandas as pd
import pywt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]
snr_levels = [30, 20, 10, 5, 0]

rng_swt = np.random.default_rng(123)
swt_features = []

for snr in snr_levels:

    for disturbance in classes:

        clean_signal = signals[disturbance]
        signal_power = np.mean(clean_signal**2)
        noise_power = signal_power / (10**(snr/10))

        for trial in range(100):

            noise = rng_swt.normal(
                0, np.sqrt(noise_power), len(clean_signal)
            )

            noisy_signal = clean_signal + noise

            # RMS features
            moving_rms = np.sqrt(
                np.convolve(
                    noisy_signal**2,
                    np.ones(50)/50,
                    mode="valid"
                )
            )

            rms = np.sqrt(np.mean(noisy_signal**2))
            peak = np.max(np.abs(noisy_signal))
            min_rms = np.min(moving_rms)
            max_rms = np.max(moving_rms)

            # Padding for SWT
            required_length = int(
                np.ceil(len(noisy_signal)/32)*32
            )

            padded_signal = np.pad(
                noisy_signal,
                (0, required_length-len(noisy_signal)),
                mode="symmetric"
            )

            # 5-level SWT
            swt_coeffs = pywt.swt(
                padded_signal, "db4", level=5
            )

            # Detail energies D5 to D1
            energies = np.array([
                np.sum(swt_coeffs[0][1]**2),
                np.sum(swt_coeffs[1][1]**2),
                np.sum(swt_coeffs[2][1]**2),
                np.sum(swt_coeffs[3][1]**2),
                np.sum(swt_coeffs[4][1]**2)
            ])

            relative = energies / np.sum(energies)

            swt_features.append({
                "SNR": snr,
                "Class": disturbance,
                "RMS": rms,
                "Peak": peak,
                "Minimum Moving RMS": min_rms,
                "Maximum Moving RMS": max_rms,
                "D5 Relative": relative[0],
                "D4 Relative": relative[1],
                "D3 Relative": relative[2],
                "D2 Relative": relative[3],
                "D1 Relative": relative[4]
            })

swt_df = pd.DataFrame(swt_features)

print("SWT Dataset Shape:", swt_df.shape)
display(swt_df.head())


# Same train-test split for both methods
feature_columns = [
    "RMS", "Peak",
    "Minimum Moving RMS",
    "Maximum Moving RMS",
    "D5 Relative", "D4 Relative",
    "D3 Relative", "D2 Relative", "D1 Relative"
]

indices = np.arange(len(combined_df))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=combined_df["SNR"].astype(str) + "_" + combined_df["Class"]
)

# DWT model
X_dwt = combined_df[feature_columns]
y = combined_df["Class"]

dwt_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

dwt_model.fit(X_dwt.iloc[train_idx], y.iloc[train_idx])

dwt_predictions = dwt_model.predict(X_dwt.iloc[test_idx])


# SWT model
X_swt = swt_df[feature_columns]

swt_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

swt_model.fit(X_swt.iloc[train_idx], y.iloc[train_idx])

swt_predictions = swt_model.predict(X_swt.iloc[test_idx])


# Comparison
comparison = pd.DataFrame({
    "Method": ["DWT", "SWT"],
    "Accuracy (%)": [
        accuracy_score(y.iloc[test_idx], dwt_predictions)*100,
        accuracy_score(y.iloc[test_idx], swt_predictions)*100
    ]
})

print("========== DWT vs SWT COMPARISON ==========")
display(comparison.round(2))
