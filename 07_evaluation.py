# %% cell 41

normal_reference_rms = np.sqrt(np.mean(x_normal**2))

def evaluate_classifier(row):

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


evaluation_df["Predicted_Class"] = evaluation_df.apply(
    evaluate_classifier, axis=1
)

print(pd.crosstab(
    evaluation_df["Actual_Class"],
    evaluation_df["Predicted_Class"],
    rownames=["Actual"],
    colnames=["Predicted"]
))

# %% cell 42
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

labels = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]

y_true = evaluation_df["Actual_Class"]
y_pred = evaluation_df["Predicted_Class"]

print("Accuracy:", accuracy_score(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    labels=labels,
    zero_division=0
))
# %% cell 45
from sklearn.metrics import accuracy_score, classification_report

y_true = robust_evaluation_df["Actual_Class"]
y_pred = robust_evaluation_df["Predicted_Class"]

print("Accuracy:", accuracy_score(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, zero_division=0))
# %% cell 47
from sklearn.metrics import accuracy_score, classification_report

y_true = robust_evaluation_df["Actual_Class"]
y_pred = robust_evaluation_df["Improved_Prediction"]

print("Improved Accuracy:", accuracy_score(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, zero_division=0))
# %% cell 48
misclassified = robust_evaluation_df[
    robust_evaluation_df["Actual_Class"] !=
    robust_evaluation_df["Improved_Prediction"]
]

print(misclassified[
    ["RMS", "150Hz_Amplitude", "D1_Energy",
     "Min_Moving_RMS", "Max_Moving_RMS",
     "Actual_Class", "Improved_Prediction"]
])
# %% cell 49
transient_values = robust_evaluation_df[
    robust_evaluation_df["Actual_Class"] == "Transient"
]

print(transient_values[
    ["D1_Energy", "Min_Moving_RMS",
     "Max_Moving_RMS", "Improved_Prediction"]
].to_string(index=True))
# %% cell 50
print(
    robust_evaluation_df.groupby("Actual_Class")["D1_Energy"]
    .agg(["min", "max", "mean", "std"])
)
# %% cell 51
robust_evaluation_df["RMS_Range"] = (
    robust_evaluation_df["Max_Moving_RMS"] -
    robust_evaluation_df["Min_Moving_RMS"]
)

print(
    robust_evaluation_df.groupby("Actual_Class")["RMS_Range"]
    .agg(["min", "max", "mean", "std"])
)
# %% cell 53
from sklearn.metrics import accuracy_score, classification_report

y_true = robust_evaluation_df["Actual_Class"]
y_pred = robust_evaluation_df["Final_Prediction"]

print("Final Candidate Accuracy:",
      accuracy_score(y_true, y_pred))

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_pred,
    zero_division=0
))
# %% cell 55
independent_test_df["Predicted_Class"] = (
    independent_test_df.apply(
        final_candidate_classifier, axis=1
    )
)

print(pd.crosstab(
    independent_test_df["Actual_Class"],
    independent_test_df["Predicted_Class"],
    rownames=["Actual"],
    colnames=["Predicted"]
))
# %% cell 56
from sklearn.metrics import accuracy_score, classification_report

y_true = independent_test_df["Actual_Class"]
y_pred = independent_test_df["Predicted_Class"]

print("Independent Test Accuracy:",
      accuracy_score(y_true, y_pred))

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_pred,
    zero_division=0
))
# %% cell 57
misclassified_test = independent_test_df[
    independent_test_df["Actual_Class"] !=
    independent_test_df["Predicted_Class"]
]

print(misclassified_test[
    ["RMS", "150Hz_Amplitude", "D1_Energy",
     "Min_Moving_RMS", "Max_Moving_RMS",
     "RMS_Range", "Actual_Class", "Predicted_Class"]
].to_string(index=False))
# %% cell 58
print(
    independent_test_df.groupby("Actual_Class")["D1_Energy"]
    .agg(["min", "max", "mean", "std"])
)
# %% cell 60
from sklearn.metrics import accuracy_score, classification_report

y_true = independent_test_df["Actual_Class"]
y_pred = independent_test_df["Revised_Prediction"]

print("Revised Accuracy:",
      accuracy_score(y_true, y_pred))

print(classification_report(
    y_true,
    y_pred,
    zero_division=0
))
# %% cell 62

# Apply the revised classifier on the final test dataset

final_test_df["Predicted_Class"] = final_test_df.apply(
    revised_classifier, axis=1
)

# Confusion matrix
confusion_matrix = pd.crosstab(
    final_test_df["Actual_Class"],
    final_test_df["Predicted_Class"]
)

print("Confusion Matrix:")
print(confusion_matrix)

# Classification report
from sklearn.metrics import accuracy_score, classification_report

accuracy = accuracy_score(
    final_test_df["Actual_Class"],
    final_test_df["Predicted_Class"]
)

print("\nFinal Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(
    final_test_df["Actual_Class"],
    final_test_df["Predicted_Class"]
))

# %% cell 70
import numpy as np

# Check available signal classes and their lengths
print("========== MONTE CARLO PREPARATION ==========")

for disturbance, test_signal in signals.items():
    print(
        disturbance,
        "| Samples:", len(test_signal),
        "| RMS:", np.sqrt(np.mean(test_signal**2))
    )

print("\nAvailable classes:", list(signals.keys()))
# %% cell 71
import numpy as np
import pandas as pd
import contextlib
import io

# Experiment settings
snr_levels = [30, 20, 10, 5, 0]
trials = 100

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]

rng_mc = np.random.default_rng(42)

results = []

print("Starting Monte Carlo Evaluation...")
print("Trials per class per SNR:", trials)

for snr in snr_levels:

    for actual_class in classes:

        original_signal = signals[actual_class]

        correct_rms = 0
        correct_wavelet = 0

        for trial in range(trials):

            # Calculate noise power for required SNR
            signal_power = np.mean(original_signal**2)
            noise_power = signal_power / (10**(snr / 10))

            noise = rng_mc.normal(
                0,
                np.sqrt(noise_power),
                len(original_signal)
            )

            noisy_signal = original_signal + noise

            # Evaluate RMS detector without printing every trial
            with contextlib.redirect_stdout(io.StringIO()):
                rms_result = rms_detector(noisy_signal)

            # Evaluate Wavelet detector without printing every trial
            with contextlib.redirect_stdout(io.StringIO()):
                wavelet_result = wavelet_detector(noisy_signal)

            if rms_result == actual_class:
                correct_rms += 1

            if wavelet_result == actual_class:
                correct_wavelet += 1

        # Store class-wise results
        results.append({
            "SNR (dB)": snr,
            "Actual Class": actual_class,
            "RMS Correct": correct_rms,
            "RMS Accuracy (%)": correct_rms,
            "Wavelet Correct": correct_wavelet,
            "Wavelet Accuracy (%)": correct_wavelet
        })

# Create detailed results table
monte_carlo_df = pd.DataFrame(results)

print("\n========== MONTE CARLO RESULTS ==========")
display(monte_carlo_df)

# Calculate average accuracy at each SNR
summary_df = monte_carlo_df.groupby("SNR (dB)").agg({
    "RMS Accuracy (%)": "mean",
    "Wavelet Accuracy (%)": "mean"
}).reset_index()

print("\n========== AVERAGE ACCURACY AT EACH SNR ==========")
display(summary_df)
# %% cell 72
# Statistical summary of Monte Carlo results

statistical_summary = monte_carlo_df.groupby("SNR (dB)").agg(
    RMS_Mean=("RMS Accuracy (%)", "mean"),
    RMS_Std=("RMS Accuracy (%)", "std"),
    Wavelet_Mean=("Wavelet Accuracy (%)", "mean"),
    Wavelet_Std=("Wavelet Accuracy (%)", "std")
).reset_index()

print("========== STATISTICAL SUMMARY ==========")

display(statistical_summary.round(2))
# %% cell 73
import matplotlib.pyplot as plt

# Sort results by SNR
plot_df = summary_df.sort_values("SNR (dB)")

# RMS Accuracy Graph
plt.figure(figsize=(8, 5))

plt.plot(
    plot_df["SNR (dB)"],
    plot_df["RMS Accuracy (%)"],
    marker='o',
    label='RMS Detector'
)

plt.xlabel("SNR (dB)")
plt.ylabel("Average Accuracy (%)")
plt.title("RMS Detector Performance at Different SNR Levels")
plt.grid(True)
plt.legend()
plt.show()


# Wavelet Accuracy Graph
plt.figure(figsize=(8, 5))

plt.plot(
    plot_df["SNR (dB)"],
    plot_df["Wavelet Accuracy (%)"],
    marker='o',
    label='Wavelet Detector'
)

plt.xlabel("SNR (dB)")
plt.ylabel("Average Accuracy (%)")
plt.title("Wavelet Detector Performance at Different SNR Levels")
plt.grid(True)
plt.legend()
plt.show()
# %% cell 75
import pandas as pd

rms_test_results = []

for disturbance in ["Normal", "Sag", "Swell", "Harmonics", "Transient"]:

    test_signal = signals[disturbance]

    print(f"\nActual Class: {disturbance}")

    prediction = rms_detector(test_signal)

    rms_test_results.append({
        "Actual Class": disturbance,
        "RMS Prediction": prediction,
        "Correct": prediction == disturbance
    })

rms_test_df = pd.DataFrame(rms_test_results)

print("\n========== CORRECTED RMS TEST RESULTS ==========")
display(rms_test_df)
# %% cell 76
import numpy as np
import pandas as pd
import contextlib
import io

snr_levels = [30, 20, 10, 5, 0]
classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]
trials = 100

rng_mc = np.random.default_rng(42)

mc_trial_results = []

for snr in snr_levels:

    for actual_class in classes:

        original_signal = signals[actual_class]

        for trial in range(trials):

            signal_power = np.mean(original_signal**2)
            noise_power = signal_power / (10**(snr / 10))

            noise = rng_mc.normal(
                0,
                np.sqrt(noise_power),
                len(original_signal)
            )

            noisy_signal = original_signal + noise

            with contextlib.redirect_stdout(io.StringIO()):
                rms_result = rms_detector(noisy_signal)

            with contextlib.redirect_stdout(io.StringIO()):
                wavelet_result = wavelet_detector(noisy_signal)

            mc_trial_results.append({
                "SNR (dB)": snr,
                "Actual Class": actual_class,
                "Trial": trial + 1,
                "RMS Correct": int(rms_result == actual_class),
                "Wavelet Correct": int(wavelet_result == actual_class)
            })

# Save all individual trial results
mc_trials_df = pd.DataFrame(mc_trial_results)

# Calculate class-wise mean and standard deviation
class_stats = mc_trials_df.groupby(
    ["SNR (dB)", "Actual Class"]
).agg(
    RMS_Mean=("RMS Correct", "mean"),
    RMS_Std=("RMS Correct", "std"),
    Wavelet_Mean=("Wavelet Correct", "mean"),
    Wavelet_Std=("Wavelet Correct", "std")
).reset_index()

# Convert accuracy into percentage
for col in ["RMS_Mean", "RMS_Std", "Wavelet_Mean", "Wavelet_Std"]:
    class_stats[col] *= 100

# Average class-wise accuracy for each SNR
summary_df = class_stats.groupby("SNR (dB)").agg(
    RMS_Accuracy=("RMS_Mean", "mean"),
    Wavelet_Accuracy=("Wavelet_Mean", "mean")
).reset_index()

print("========== CLASS-WISE MONTE CARLO STATISTICS ==========")
display(class_stats.round(2))

print("\n========== UPDATED MONTE CARLO SUMMARY ==========")
display(summary_df.round(2))
# %% cell 77
import matplotlib.pyplot as plt

plot_df = summary_df.sort_values("SNR (dB)")

# Combined comparison graph
plt.figure(figsize=(9, 5))

plt.plot(
    plot_df["SNR (dB)"],
    plot_df["RMS_Accuracy"],
    marker='o',
    label='Corrected RMS Detector'
)

plt.plot(
    plot_df["SNR (dB)"],
    plot_df["Wavelet_Accuracy"],
    marker='s',
    label='Wavelet Detector'
)

plt.xlabel("SNR (dB)")
plt.ylabel("Average Accuracy (%)")
plt.title("Monte Carlo Performance Comparison")
plt.ylim(0, 100)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
# %% cell 78
import numpy as np
import pandas as pd
import pywt

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]

wavelet_features = []

for disturbance in classes:

    test_signal = signals[disturbance]

    # Apply 5-level DWT
    coefficients = pywt.wavedec(
        test_signal,
        wavelet='db4',
        level=5
    )

    A5, D5, D4, D3, D2, D1 = coefficients

    # Calculate energy of each detail coefficient
    energies = {
        "D5_Energy": np.sum(D5**2),
        "D4_Energy": np.sum(D4**2),
        "D3_Energy": np.sum(D3**2),
        "D2_Energy": np.sum(D2**2),
        "D1_Energy": np.sum(D1**2)
    }

    wavelet_features.append({
        "Actual Class": disturbance,
        **energies
    })

# Create feature table
wavelet_features_df = pd.DataFrame(wavelet_features)

print("========== WAVELET FEATURE ANALYSIS ==========")
display(wavelet_features_df.round(6))
# %% cell 80
import pandas as pd

improved_results = []

for disturbance in ["Normal", "Sag", "Swell", "Harmonics", "Transient"]:

    test_signal = signals[disturbance]

    prediction = improved_wavelet_detector(test_signal)

    improved_results.append({
        "Actual Class": disturbance,
        "Predicted Class": prediction,
        "Correct": disturbance == prediction
    })

improved_wavelet_df = pd.DataFrame(improved_results)

print("\n========== IMPROVED WAVELET RESULTS ==========")
display(improved_wavelet_df)

accuracy = improved_wavelet_df["Correct"].mean() * 100

print("Overall Accuracy:", accuracy, "%")
# %% cell 81
import numpy as np
import pandas as pd
import contextlib
import io

snr_levels = [30, 20, 10, 5, 0]
classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]
trials = 100

rng_mc = np.random.default_rng(42)

improved_mc_results = []

for snr in snr_levels:

    for actual_class in classes:

        original_signal = signals[actual_class]

        for trial in range(trials):

            # Calculate noise power
            signal_power = np.mean(original_signal**2)
            noise_power = signal_power / (10 ** (snr / 10))

            noise = rng_mc.normal(
                0,
                np.sqrt(noise_power),
                len(original_signal)
            )

            noisy_signal = original_signal + noise

            # Corrected RMS detector
            with contextlib.redirect_stdout(io.StringIO()):
                rms_result = rms_detector(noisy_signal)

            # Improved Wavelet detector
            with contextlib.redirect_stdout(io.StringIO()):
                wavelet_result = improved_wavelet_detector(noisy_signal)

            improved_mc_results.append({
                "SNR (dB)": snr,
                "Actual Class": actual_class,
                "Trial": trial + 1,
                "RMS Correct": int(rms_result == actual_class),
                "Wavelet Correct": int(wavelet_result == actual_class)
            })

# Store all 2500 trial results
improved_mc_df = pd.DataFrame(improved_mc_results)

# Calculate class-wise accuracy
improved_class_stats = improved_mc_df.groupby(
    ["SNR (dB)", "Actual Class"]
).agg(
    RMS_Accuracy=("RMS Correct", "mean"),
    Wavelet_Accuracy=("Wavelet Correct", "mean"),
    Wavelet_Std=("Wavelet Correct", "std")
).reset_index()

# Convert accuracy and standard deviation to percentage
improved_class_stats["RMS_Accuracy"] *= 100
improved_class_stats["Wavelet_Accuracy"] *= 100
improved_class_stats["Wavelet_Std"] *= 100

# Average accuracy across five classes
improved_summary = improved_class_stats.groupby(
    "SNR (dB)"
).agg(
    RMS_Accuracy=("RMS_Accuracy", "mean"),
    Wavelet_Accuracy=("Wavelet_Accuracy", "mean")
).reset_index()

print("========== IMPROVED WAVELET MONTE CARLO RESULTS ==========")
display(improved_class_stats.round(2))

print("\n========== FINAL DETECTOR COMPARISON ==========")
display(improved_summary.round(2))
# %% cell 82
import numpy as np
import pandas as pd
import pywt

snr_levels = [30, 20, 10, 5, 0]
classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]

rng_diag = np.random.default_rng(42)

diagnostic_results = []

for snr in snr_levels:

    for actual_class in classes:

        original_signal = signals[actual_class]

        signal_power = np.mean(original_signal**2)
        noise_power = signal_power / (10**(snr / 10))

        noise = rng_diag.normal(
            0,
            np.sqrt(noise_power),
            len(original_signal)
        )

        noisy_signal = original_signal + noise

        coefficients = pywt.wavedec(
            noisy_signal,
            wavelet='db4',
            level=5
        )

        A5, D5, D4, D3, D2, D1 = coefficients

        diagnostic_results.append({
            "SNR": snr,
            "Actual Class": actual_class,
            "D5 Energy": np.sum(D5**2),
            "D4 Energy": np.sum(D4**2),
            "D3 Energy": np.sum(D3**2),
            "D2 Energy": np.sum(D2**2),
            "D1 Energy": np.sum(D1**2)
        })

diagnostic_df = pd.DataFrame(diagnostic_results)

print("========== WAVELET ENERGY UNDER NOISE ==========")
display(diagnostic_df.round(4))
# %% cell 83
import numpy as np
import pandas as pd
import pywt

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]

feature_results = []

for disturbance in classes:

    test_signal = signals[disturbance]

    coefficients = pywt.wavedec(
        test_signal,
        'db4',
        level=5
    )

    A5, D5, D4, D3, D2, D1 = coefficients

    energies = np.array([
        np.sum(D5**2),
        np.sum(D4**2),
        np.sum(D3**2),
        np.sum(D2**2),
        np.sum(D1**2)
    ])

    total_energy = np.sum(energies)

    relative_energies = energies / total_energy

    feature_results.append({
        "Class": disturbance,
        "D5 Relative": relative_energies[0],
        "D4 Relative": relative_energies[1],
        "D3 Relative": relative_energies[2],
        "D2 Relative": relative_energies[3],
        "D1 Relative": relative_energies[4]
    })

relative_energy_df = pd.DataFrame(feature_results)

print("========== NORMALIZED WAVELET ENERGY ==========")
display(relative_energy_df.round(4))
# %% cell 84
import numpy as np
import pandas as pd
import pywt

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]
snr_levels = [30, 20, 10, 5, 0]

rng_relative = np.random.default_rng(42)
relative_mc_results = []

for snr in snr_levels:
    for disturbance in classes:

        clean_signal = signals[disturbance]

        for trial in range(100):

            signal_power = np.mean(clean_signal**2)
            noise_power = signal_power / (10**(snr/10))

            noise = rng_relative.normal(
                0, np.sqrt(noise_power), len(clean_signal)
            )

            noisy_signal = clean_signal + noise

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

            total_energy = np.sum(energies)
            relative = energies / total_energy

            relative_mc_results.append({
                "SNR": snr,
                "Class": disturbance,
                "Trial": trial + 1,
                "D5 Relative": relative[0],
                "D4 Relative": relative[1],
                "D3 Relative": relative[2],
                "D2 Relative": relative[3],
                "D1 Relative": relative[4]
            })

relative_mc_df = pd.DataFrame(relative_mc_results)

print("Total Monte Carlo samples:", len(relative_mc_df))
display(relative_mc_df.head())
# %% cell 85
relative_summary = (
    relative_mc_df
    .groupby(["SNR", "Class"])
    .agg({
        "D5 Relative": ["mean", "std"],
        "D4 Relative": ["mean", "std"],
        "D3 Relative": ["mean", "std"],
        "D2 Relative": ["mean", "std"],
        "D1 Relative": ["mean", "std"]
    })
)

display(relative_summary.round(4))
# %% cell 86
import matplotlib.pyplot as plt

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]
snr_levels = [30, 20, 10, 5, 0]

wavelet_levels = [
    "D5 Relative",
    "D4 Relative",
    "D3 Relative",
    "D2 Relative",
    "D1 Relative"
]

for level in wavelet_levels:

    plt.figure(figsize=(9, 5))

    for disturbance in classes:

        values = []

        for snr in snr_levels:

            subset = relative_mc_df[
                (relative_mc_df["SNR"] == snr) &
                (relative_mc_df["Class"] == disturbance)
            ]

            values.append(subset[level].mean())

        plt.plot(snr_levels, values, marker='o',
                 label=disturbance)

    plt.xlabel("SNR (dB)")
    plt.ylabel("Mean Relative Energy")
    plt.title(f"{level} Across Different SNR Levels")
    plt.xticks(snr_levels)
    plt.grid(True)
    plt.legend()
    plt.show()
# %% cell 89
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]

for snr in [30, 20, 10, 5, 0]:

    subset = hybrid_mc_df[hybrid_mc_df["SNR"] == snr]

    cm = confusion_matrix(
        subset["Actual Class"],
        subset["Predicted Class"],
        labels=classes
    )

    print(f"\n========== SNR: {snr} dB ==========")

    print("\nClassification Report:")

    print(classification_report(
        subset["Actual Class"],
        subset["Predicted Class"],
        labels=classes,
        zero_division=0
    ))

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=classes,
        yticklabels=classes,
        cmap="Blues"
    )

    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.title(f"Hybrid Detector Confusion Matrix - {snr} dB")
    plt.show()
# %% cell 90
branch_summary = (
    hybrid_mc_df
    .groupby(["SNR", "Predicted Class"])
    .size()
    .unstack(fill_value=0)
)

branch_summary["Total"] = branch_summary.sum(axis=1)

print("========== HYBRID DETECTOR BRANCH ANALYSIS ==========")

display(branch_summary)
# %% cell 91
# Analyse D3 and D4 energy distributions
diagnostic_summary = (
    relative_mc_df
    .groupby(["SNR", "Class"])
    .agg({
        "D4 Relative": ["mean", "median", "min", "max"],
        "D3 Relative": ["mean", "median", "min", "max"],
        "D2 Relative": ["mean", "median", "min", "max"]
    })
)

print("========== WAVELET THRESHOLD DIAGNOSTICS ==========")

display(diagnostic_summary.round(4))
# %% cell 96
import pandas as pd
from sklearn.metrics import accuracy_score

# Actual test labels and SNR values
actual_test = y.iloc[test_idx].reset_index(drop=True)
test_snr = combined_df["SNR"].iloc[test_idx].reset_index(drop=True)

dwt_pred = pd.Series(dwt_predictions)
swt_pred = pd.Series(swt_predictions)

snr_comparison = []

for snr in [0, 5, 10, 20, 30]:

    mask = test_snr == snr

    dwt_acc = accuracy_score(
        actual_test[mask],
        dwt_pred[mask]
    ) * 100

    swt_acc = accuracy_score(
        actual_test[mask],
        swt_pred[mask]
    ) * 100

    snr_comparison.append({
        "SNR (dB)": snr,
        "DWT Accuracy (%)": dwt_acc,
        "SWT Accuracy (%)": swt_acc,
        "Difference (%)": swt_acc - dwt_acc
    })

snr_comparison_df = pd.DataFrame(snr_comparison)

display(snr_comparison_df.round(2))
# %% cell 98
import pandas as pd
from sklearn.metrics import accuracy_score

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]

actual = y.iloc[test_idx].reset_index(drop=True)
dwt_pred = pd.Series(dwt_predictions)
swt_pred = pd.Series(swt_predictions)

class_comparison = []

for cls in classes:

    mask = actual == cls

    dwt_accuracy = accuracy_score(
        actual[mask],
        dwt_pred[mask]
    ) * 100

    swt_accuracy = accuracy_score(
        actual[mask],
        swt_pred[mask]
    ) * 100

    class_comparison.append({
        "Class": cls,
        "DWT Accuracy (%)": dwt_accuracy,
        "SWT Accuracy (%)": swt_accuracy,
        "Improvement (%)": swt_accuracy - dwt_accuracy
    })

class_comparison_df = pd.DataFrame(class_comparison)

print("========== CLASS-WISE DWT vs SWT ==========")
display(class_comparison_df.round(2))
# %% cell 99
import numpy as np
import matplotlib.pyplot as plt

x = np.arange(len(class_comparison_df))
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(
    x - width/2,
    class_comparison_df["DWT Accuracy (%)"],
    width,
    label="DWT"
)

plt.bar(
    x + width/2,
    class_comparison_df["SWT Accuracy (%)"],
    width,
    label="SWT"
)

plt.xlabel("Disturbance Class")
plt.ylabel("Classification Accuracy (%)")
plt.title("Class-wise DWT vs SWT Comparison")

plt.xticks(x, class_comparison_df["Class"])
plt.ylim(0, 110)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.show()
