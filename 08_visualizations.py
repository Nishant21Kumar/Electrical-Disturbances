# %% cell 14
# COEFFIENT VALUES

group_names = ['A4', 'D4', 'D3', 'D2', 'D1']

normal_max = [
    np.max(np.abs(c)) for c in coeff_normal
]

transient_max = [
    np.max(np.abs(c)) for c in coeff_transient
]

positions = np.arange(len(group_names))
width = 0.35

plt.figure(figsize=(10, 5))

plt.bar(
    positions - width/2,
    normal_max,
    width,
    label='Normal Signal'
)

plt.bar(
    positions + width/2,
    transient_max,
    width,
    label='Transient Signal'
)

plt.xticks(positions, group_names)
plt.xlabel('Wavelet Coefficient Group')
plt.ylabel('Maximum Absolute Coefficient')
plt.title('Wavelet Coefficients: Normal vs Transient Signal')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.show()
# %% cell 24
# Normal, sag, and swell

plt.figure(figsize=(12, 5))

plt.plot(t, x_normal, label="Normal")
plt.plot(t, x_sag, label="Voltage Sag")
plt.plot(t, x_swell, label="Voltage Swell")

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Comparison of Normal, Sag and Swell Signals")
plt.legend()
plt.grid()
plt.show()
# %% cell 94
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=classes)

fig, ax = plt.subplots(figsize=(8, 6))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

disp.plot(cmap="Blues", values_format="d", ax=ax)
plt.title("Random Forest Confusion Matrix")
plt.show()


# Feature Importance
importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": rf_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("========== FEATURE IMPORTANCE ==========")
display(importance_df.round(4))

plt.figure(figsize=(9, 5))
plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)
plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Random Forest Feature Importance")
plt.gca().invert_yaxis()
plt.grid(axis="x")
plt.show()
# %% cell 97
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.plot(
    snr_comparison_df["SNR (dB)"],
    snr_comparison_df["DWT Accuracy (%)"],
    marker="o",
    label="DWT"
)

plt.plot(
    snr_comparison_df["SNR (dB)"],
    snr_comparison_df["SWT Accuracy (%)"],
    marker="s",
    label="SWT"
)

plt.xlabel("SNR (dB)")
plt.ylabel("Classification Accuracy (%)")
plt.title("DWT vs SWT Performance at Different SNR Levels")

plt.xticks([0, 5, 10, 20, 30])
plt.ylim(0, 105)
plt.grid(True)
plt.legend()
plt.show()

