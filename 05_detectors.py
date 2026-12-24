# %% cell 15
# TRANSIENT DETECTION USING WAVELET D1 COEFFIECIENTS AND THRESHOLDING

# Calculate maximum absolute D1 coefficient
d1_normal = np.max(np.abs(coeff_normal[-1]))
d1_transient = np.max(np.abs(coeff_transient[-1]))

# Set an initial experimental threshold
threshold = 0.1

print("Normal signal D1:", d1_normal)
print("Transient signal D1:", d1_transient)
print("Detection threshold:", threshold)

if d1_normal > threshold:
    print("Normal signal: Disturbance detected")
else:
    print("Normal signal: No disturbance detected")

if d1_transient > threshold:
    print("Transient signal: Disturbance detected")
else:
    print("Transient signal: No disturbance detected")
# %% cell 16
# VOLTAGE SAG SIMULATION AND DETECTION USING WAVELET DECOMPOSITION

# Create a copy of the normal signal
x_sag = x_normal.copy()

# Define the sag interval: 0.04 s to 0.06 s
sag_region = (t >= 0.04) & (t <= 0.06)

# Reduce the signal amplitude by 50% during the sag
x_sag[sag_region] = 0.5 * x_sag[sag_region]

# Perform wavelet decomposition
coeff_sag = pywt.wavedec(x_sag, 'db4', level=4)

# Extract the maximum absolute D1 coefficient
d1_sag = np.max(np.abs(coeff_sag[-1]))

print("Normal signal D1:", d1_normal)
print("Transient signal D1:", d1_transient)
print("Sag signal D1:", d1_sag)

# Apply our existing threshold
if d1_sag > threshold:
    print("Sag signal: Disturbance detected")
else:
    print("Sag signal: No disturbance detected")
# %% cell 18
# VOLTAGE SAG DETECTION USING RMS RATION AND THRESHOLDING

# Calculate RMS of the normal signal
normal_rms = np.sqrt(np.mean(x_normal**2))

# Calculate RMS during the suspected disturbance
observed_rms = np.sqrt(np.mean(x_sag[sag_region]**2))

# Calculate the ratio of observed RMS to normal RMS
rms_ratio = observed_rms / normal_rms

# Set an illustrative sag threshold
sag_threshold = 0.8

print("Normal RMS:", normal_rms)
print("Observed RMS:", observed_rms)
print("RMS ratio:", rms_ratio)

if rms_ratio < sag_threshold:
    print("Voltage sag detected")
else:
    print("No voltage sag detected")
# %% cell 19
# VOLTAGE SAG ANALYSIS USING MOVING RMS

# Calculate moving RMS across the entire signal

window_size = 100

moving_rms = []

for i in range(len(x_sag) - window_size + 1):
    window = x_sag[i:i + window_size]
    rms_value = np.sqrt(np.mean(window**2))
    moving_rms.append(rms_value)

# Time corresponding to the centre of each window
rms_time = t[window_size // 2:
             len(t) - window_size // 2 + 1]

# Plot moving RMS
plt.figure(figsize=(12, 5))

plt.plot(rms_time, moving_rms)

plt.xlabel("Time (seconds)")
plt.ylabel("RMS")
plt.title("Moving RMS of the Signal with Voltage Sag")
plt.grid(True)

plt.show()
# %% cell 20
# VOLTAGE SAG DETECTION USING MOVING RMS AND THRESHOLDING

# Reference RMS of the normal signal
normal_rms = np.sqrt(np.mean(x_normal**2))

# Set the detection threshold
threshold_rms = 0.8 * normal_rms

# Identify windows with unusually low RMS
sag_detected = np.array(moving_rms) < threshold_rms

print("Normal RMS:", normal_rms)
print("Detection threshold:", threshold_rms)
print("Number of windows flagged:", np.sum(sag_detected))

# Plot RMS and the detection threshold
plt.figure(figsize=(12, 5))

plt.plot(rms_time, moving_rms, label="Moving RMS")
plt.axhline(
    threshold_rms,
    linestyle="--",
    label="Sag detection threshold"
)

plt.xlabel("Time (seconds)")
plt.ylabel("RMS")
plt.title("Moving RMS with Sag Detection Threshold")
plt.grid(True)
plt.legend()

plt.show()
# %% cell 21
# ESTIMATION OF VOLTAGE SAG START AND END TIME USING MOVING RMS AND THRESHOLDING

# Find indices of windows flagged as possible sag
detected_indices = np.where(sag_detected)[0]

if len(detected_indices) > 0:
    start_time = rms_time[detected_indices[0]]
    end_time = rms_time[detected_indices[-1]]

    print("Possible sag begins around:", start_time, "seconds")
    print("Possible sag ends around:", end_time, "seconds")
else:
    print("No sag detected")
# %% cell 31

def classify_disturbance(row):

    normal_rms = final_features.loc["Normal", "RMS"]

    # Check for harmonics
    if row["150Hz_Amplitude"] > 0.2:
        return "Harmonics"

    # Check for transient
    elif row["D1_Energy"] > 0.1:
        return "Transient"

    # Check for voltage sag
    elif row["Min_Moving_RMS"] < 0.9 * normal_rms:
        return "Voltage Sag"

    # Check for voltage swell
    elif row["Max_Moving_RMS"] > 1.1 * normal_rms:
        return "Voltage Swell"

    else:
        return "Normal"


# Apply classification to all signals
final_features["Predicted_Class"] = final_features.apply(
    classify_disturbance, axis=1
)

print(final_features[["Predicted_Class"]])

# %% cell 44
normal_reference_rms = np.sqrt(np.mean(x_normal**2))

def robust_classifier(row):

    if row["150Hz_Amplitude"] > 0.2:
        return "Harmonics"

    elif row["D1_Energy"] > 0.1:
        return "Transient"

    elif row["Min_Moving_RMS"] < 0.9 * normal_reference_rms:
        return "Sag"

    elif row["Max_Moving_RMS"] > 1.1 * normal_reference_rms:
        return "Swell"

    else:
        return "Normal"


robust_evaluation_df["Predicted_Class"] = (
    robust_evaluation_df.apply(robust_classifier, axis=1)
)

print(pd.crosstab(
    robust_evaluation_df["Actual_Class"],
    robust_evaluation_df["Predicted_Class"],
    rownames=["Actual"],
    colnames=["Predicted"]
))
# %% cell 46
def improved_classifier(row):

    if row["150Hz_Amplitude"] > 0.2:
        return "Harmonics"

    elif row["Min_Moving_RMS"] < 0.9 * normal_reference_rms:
        return "Sag"

    elif row["Max_Moving_RMS"] > 1.1 * normal_reference_rms:
        return "Swell"

    elif row["D1_Energy"] > 0.1:
        return "Transient"

    else:
        return "Normal"


robust_evaluation_df["Improved_Prediction"] = (
    robust_evaluation_df.apply(improved_classifier, axis=1)
)

print(pd.crosstab(
    robust_evaluation_df["Actual_Class"],
    robust_evaluation_df["Improved_Prediction"]
))
# %% cell 52
def final_candidate_classifier(row):

    rms_range = row["RMS_Range"]

    if row["150Hz_Amplitude"] > 0.2:
        return "Harmonics"

    elif row["Min_Moving_RMS"] < 0.9 * normal_reference_rms:
        return "Sag"

    elif (row["Max_Moving_RMS"] > 1.1 * normal_reference_rms
          and rms_range > 0.2):
        return "Swell"

    elif (row["D1_Energy"] > 0.1
          and rms_range < 0.2):
        return "Transient"

    else:
        return "Normal"


robust_evaluation_df["Final_Prediction"] = (
    robust_evaluation_df.apply(
        final_candidate_classifier, axis=1
    )
)

print(pd.crosstab(
    robust_evaluation_df["Actual_Class"],
    robust_evaluation_df["Final_Prediction"]
))
# %% cell 59
def revised_classifier(row):

    if row["150Hz_Amplitude"] > 0.2:
        return "Harmonics"

    elif row["Min_Moving_RMS"] < 0.9 * normal_reference_rms:
        return "Sag"

    elif (row["Max_Moving_RMS"] > 1.1 * normal_reference_rms
          and row["RMS_Range"] > 0.2):
        return "Swell"

    elif (row["D1_Energy"] > 0.1987
          and row["RMS_Range"] < 0.2):
        return "Transient"

    else:
        return "Normal"


independent_test_df["Revised_Prediction"] = (
    independent_test_df.apply(revised_classifier, axis=1)
)

print(pd.crosstab(
    independent_test_df["Actual_Class"],
    independent_test_df["Revised_Prediction"]
))
# %% cell 67
import numpy as np

def rms_detector(signal, fs=5000):

    # Calculate reference RMS
    reference_rms = 2 / np.sqrt(2)

    # Moving RMS window
    window_size = int(0.01 * fs)

    moving_rms = np.sqrt(
        np.convolve(
            signal**2,
            np.ones(window_size) / window_size,
            mode='same'
        )
    )

    min_rms = np.min(moving_rms)
    max_rms = np.max(moving_rms)
    rms_range = max_rms - min_rms

    # RMS-based classification
    if min_rms < 0.9 * reference_rms:
        prediction = "Sag"

    elif max_rms > 1.1 * reference_rms and rms_range > 0.2:
        prediction = "Swell"

    else:
        prediction = "Normal"

    print("========== RMS-BASED DETECTOR ==========")
    print("Reference RMS:", reference_rms)
    print("Minimum Moving RMS:", min_rms)
    print("Maximum Moving RMS:", max_rms)
    print("RMS Range:", rms_range)
    print("Predicted Class:", prediction)

    return prediction


# Test using the existing signal
rms_prediction = rms_detector(signal)
# %% cell 68
import numpy as np
import pywt

def wavelet_detector(signal):

    # Apply 5-level DWT
    coefficients = pywt.wavedec(
        signal,
        wavelet='db4',
        level=5
    )

    A5, D5, D4, D3, D2, D1 = coefficients

    # Calculate detail energies
    energies = {
        "D5": np.sum(D5**2),
        "D4": np.sum(D4**2),
        "D3": np.sum(D3**2),
        "D2": np.sum(D2**2),
        "D1": np.sum(D1**2)
    }

    total_detail_energy = sum(energies.values())

    print("========== WAVELET-BASED DETECTOR ==========")
    print("\nDetail Coefficient Energies:")

    for level, energy in energies.items():
        print(f"{level} Energy: {energy:.6f}")

    print("\nTotal Detail Energy:", total_detail_energy)

    # Preliminary energy-based detection
    if energies["D1"] > 0.1987:
        prediction = "Transient"
    else:
        prediction = "Normal"

    print("\nPredicted Class:", prediction)

    return prediction


# Test using existing signal
wavelet_prediction = wavelet_detector(signal)
# %% cell 74
import numpy as np

def rms_detector(signal, fs=5000):

    reference_rms = 2 / np.sqrt(2)

    window_size = int(0.01 * fs)

    # Valid convolution avoids zero-padding boundary effects
    moving_rms = np.sqrt(
        np.convolve(
            signal**2,
            np.ones(window_size) / window_size,
            mode='valid'
        )
    )

    min_rms = np.min(moving_rms)
    max_rms = np.max(moving_rms)
    rms_range = max_rms - min_rms

    if min_rms < 0.9 * reference_rms:
        prediction = "Sag"

    elif max_rms > 1.1 * reference_rms and rms_range > 0.2:
        prediction = "Swell"

    else:
        prediction = "Normal"

    print("========== CORRECTED RMS DETECTOR ==========")
    print("Minimum Moving RMS:", min_rms)
    print("Maximum Moving RMS:", max_rms)
    print("RMS Range:", rms_range)
    print("Predicted Class:", prediction)

    return prediction
# %% cell 79
import numpy as np
import pywt

def improved_wavelet_detector(signal):

    # 5-level DWT
    coefficients = pywt.wavedec(
        signal,
        wavelet='db4',
        level=5
    )

    A5, D5, D4, D3, D2, D1 = coefficients

    # Calculate detail energies
    D5_energy = np.sum(D5**2)
    D4_energy = np.sum(D4**2)
    D3_energy = np.sum(D3**2)
    D2_energy = np.sum(D2**2)
    D1_energy = np.sum(D1**2)

    # Classification rules
    if D1_energy > 0.2:
        prediction = "Transient"

    elif D4_energy > 10:
        prediction = "Harmonics"

    elif D5_energy < 85:
        prediction = "Sag"

    elif D5_energy > 100:
        prediction = "Swell"

    else:
        prediction = "Normal"

    print("========== IMPROVED WAVELET DETECTOR ==========")
    print("D5 Energy:", D5_energy)
    print("D4 Energy:", D4_energy)
    print("D3 Energy:", D3_energy)
    print("D2 Energy:", D2_energy)
    print("D1 Energy:", D1_energy)
    print("Predicted Class:", prediction)

    return prediction
# %% cell 87
import numpy as np
import pywt
import pandas as pd

def hybrid_detector(test_signal, fs=5000):

    # 5-level db4 wavelet decomposition
    coeffs = pywt.wavedec(test_signal, "db4", level=5)

    A5, D5, D4, D3, D2, D1 = coeffs

    # Calculate detail-level energies
    energies = np.array([
        np.sum(D5**2),
        np.sum(D4**2),
        np.sum(D3**2),
        np.sum(D2**2),
        np.sum(D1**2)
    ])

    # Normalized relative energies
    total_energy = np.sum(energies)
    relative = energies / total_energy

    D4_relative = relative[1]
    D3_relative = relative[2]

    # Hybrid classification
    if D4_relative > 0.08:
        prediction = "Harmonics"

    elif D3_relative > 0.04:
        prediction = "Transient"

    else:
        prediction = rms_detector(test_signal, fs)

    return prediction


# Test on all five clean signals
hybrid_results = []

for disturbance in ["Normal", "Sag", "Swell", "Harmonics", "Transient"]:

    test_signal = signals[disturbance]

    prediction = hybrid_detector(test_signal)

    hybrid_results.append({
        "Actual Class": disturbance,
        "Predicted Class": prediction,
        "Correct": disturbance == prediction
    })

hybrid_df = pd.DataFrame(hybrid_results)

display(hybrid_df)
print("Clean Signal Accuracy:",
      round(hybrid_df["Correct"].mean() * 100, 2), "%")
# %% cell 88
import numpy as np
import pandas as pd
import pywt

# RMS detector without diagnostic print statements
def rms_detector_quiet(test_signal, fs=5000):

    reference_rms = 2 / np.sqrt(2)
    window_size = int(0.01 * fs)

    moving_rms = np.sqrt(
        np.convolve(
            test_signal**2,
            np.ones(window_size) / window_size,
            mode="valid"
        )
    )

    min_rms = np.min(moving_rms)
    max_rms = np.max(moving_rms)
    rms_range = max_rms - min_rms

    if min_rms < 0.9 * reference_rms:
        return "Sag"

    elif max_rms > 1.1 * reference_rms and rms_range > 0.2:
        return "Swell"

    else:
        return "Normal"


# Hybrid detector for Monte Carlo testing
def hybrid_detector_mc(test_signal, fs=5000):

    coeffs = pywt.wavedec(test_signal, "db4", level=5)

    A5, D5, D4, D3, D2, D1 = coeffs

    energies = np.array([
        np.sum(D5**2),
        np.sum(D4**2),
        np.sum(D3**2),
        np.sum(D2**2),
        np.sum(D1**2)
    ])

    relative = energies / np.sum(energies)

    D4_relative = relative[1]
    D3_relative = relative[2]

    if D4_relative > 0.08:
        return "Harmonics"

    elif D3_relative > 0.04:
        return "Transient"

    else:
        return rms_detector_quiet(test_signal, fs)


# Monte Carlo evaluation
classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]
snr_levels = [30, 20, 10, 5, 0]

rng_hybrid = np.random.default_rng(42)
hybrid_mc_results = []

for snr in snr_levels:

    for disturbance in classes:

        clean_signal = signals[disturbance]
        signal_power = np.mean(clean_signal**2)
        noise_power = signal_power / (10**(snr / 10))

        for trial in range(100):

            noise = rng_hybrid.normal(
                0,
                np.sqrt(noise_power),
                len(clean_signal)
            )

            noisy_signal = clean_signal + noise

            prediction = hybrid_detector_mc(noisy_signal)

            hybrid_mc_results.append({
                "SNR": snr,
                "Actual Class": disturbance,
                "Predicted Class": prediction,
                "Correct": prediction == disturbance
            })


hybrid_mc_df = pd.DataFrame(hybrid_mc_results)

print("Total Monte Carlo samples:", len(hybrid_mc_df))

hybrid_summary = (
    hybrid_mc_df
    .groupby(["SNR", "Actual Class"])["Correct"]
    .agg(["mean", "std"])
    .reset_index()
)

hybrid_summary["Accuracy (%)"] = (
    hybrid_summary["mean"] * 100
)

hybrid_summary["Std (%)"] = (
    hybrid_summary["std"] * 100
)

display(
    hybrid_summary[
        ["SNR", "Actual Class", "Accuracy (%)", "Std (%)"]
    ].round(2)
)
