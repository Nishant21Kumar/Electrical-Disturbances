# %% cell 17
# CHECKING THE RMS VALUES

# RMS before the sag
rms_before = np.sqrt(np.mean(x_sag[t < 0.04]**2))

# RMS during the sag
rms_during = np.sqrt(np.mean(x_sag[sag_region]**2))

# RMS after the sag
rms_after = np.sqrt(np.mean(x_sag[t > 0.06]**2))

print("RMS before sag:", rms_before)
print("RMS during sag:", rms_during)
print("RMS after sag:", rms_after)
# %% cell 23
# Calculating the RMS Value for our Voltage swell signal

before_swell = (t < 0.04)
during_swell = (t >= 0.04) & (t <= 0.06)
after_swell = (t > 0.06)

rms_before = np.sqrt(np.mean(x_swell[before_swell]**2))
rms_during = np.sqrt(np.mean(x_swell[during_swell]**2))
rms_after = np.sqrt(np.mean(x_swell[after_swell]**2))

print("RMS before swell:", rms_before)
print("RMS during swell:", rms_during)
print("RMS after swell:", rms_after)
# %% cell 27
# Wavelet feature comparison table for all five signal types

import pandas as pd

signals = {
    "Normal": x_normal,
    "Sag": x_sag,
    "Swell": x_swell,
    "Harmonics": x_harmonic,
    "Transient": x_transient
}

results = {}

for name, signal in signals.items():

    coeff = pywt.wavedec(signal, 'db4', level=4)

    results[name] = [
        np.max(np.abs(c)) for c in coeff
    ]

df = pd.DataFrame(
    results,
    index=['A4', 'D4', 'D3', 'D2', 'D1']
)

print(df.round(4))
# %% cell 28
# Calculate wavelet energy


import numpy as np
import pandas as pd
import pywt

signals = {
    "Normal": x_normal,
    "Sag": x_sag,
    "Swell": x_swell,
    "Harmonics": x_harmonic,
    "Transient": x_transient
}

energy_results = {}

for name, signal in signals.items():

    coeff = pywt.wavedec(signal, 'db4', level=4)

    energy_results[name] = [
        np.sum(c**2) for c in coeff
    ]

energy_df = pd.DataFrame(
    energy_results,
    index=['A4_Energy', 'D4_Energy', 'D3_Energy',
           'D2_Energy', 'D1_Energy']
)

print(energy_df.round(4))

# %% cell 29
# Calculate RMS, peak amplitude and Fourier features


feature_results = {}

for name, signal in signals.items():

    # RMS value
    rms = np.sqrt(np.mean(signal**2))

    # Maximum absolute amplitude
    peak = np.max(np.abs(signal))

    # Fourier Transform
    spectrum = np.abs(np.fft.rfft(signal)) * 2 / len(signal)
    frequencies = np.fft.rfftfreq(len(signal), d=1/fs)

    # Find amplitudes near 50 Hz and 150 Hz
    idx_50 = np.argmin(np.abs(frequencies - 50))
    idx_150 = np.argmin(np.abs(frequencies - 150))

    fundamental = spectrum[idx_50]
    third_harmonic = spectrum[idx_150]

    feature_results[name] = {
        "RMS": rms,
        "Peak_Amplitude": peak,
        "50Hz_Amplitude": fundamental,
        "150Hz_Amplitude": third_harmonic
    }

basic_features = pd.DataFrame(feature_results).T

print(basic_features.round(4))


# Combine all features

final_features = pd.concat(
    [basic_features, energy_df.T],
    axis=1
)

print(final_features.round(4))
# %% cell 30
# add minimum and maximum moving RMS values


moving_features = {}

window_size = 100

for name, signal in signals.items():

    rms_values = []

    for i in range(len(signal) - window_size + 1):
        window = signal[i:i + window_size]
        rms_value = np.sqrt(np.mean(window**2))
        rms_values.append(rms_value)

    moving_features[name] = {
        "Min_Moving_RMS": np.min(rms_values),
        "Max_Moving_RMS": np.max(rms_values)
    }

moving_df = pd.DataFrame(moving_features).T

final_features = pd.concat(
    [basic_features, energy_df.T, moving_df],
    axis=1
)

print(final_features.round(4))


final_features.to_csv("electrical_disturbance_features.csv")

print("Feature dataset saved successfully!")
# %% cell 33

# Calculate wavelet features
coeff_test = pywt.wavedec(x_sag_test, 'db4', level=4)

d1_energy_test = np.sum(coeff_test[-1]**2)

# Calculate RMS and Fourier features
rms_test = np.sqrt(np.mean(x_sag_test**2))
peak_test = np.max(np.abs(x_sag_test))

spectrum_test = np.abs(np.fft.rfft(x_sag_test)) * 2 / len(x_sag_test)
frequencies_test = np.fft.rfftfreq(len(x_sag_test), d=1/fs)

idx_150 = np.argmin(np.abs(frequencies_test - 150))
amp_150_test = spectrum_test[idx_150]

# Create feature row
test_row = pd.Series({
    "RMS": rms_test,
    "Peak_Amplitude": peak_test,
    "150Hz_Amplitude": amp_150_test,
    "D1_Energy": d1_energy_test,
    "Min_Moving_RMS": min(rms_values_test),
    "Max_Moving_RMS": max(rms_values_test)
})

# Classify
prediction = classify_disturbance(test_row)

print("Predicted disturbance:", prediction)

# %% cell 37

# Calculate moving RMS
rms_values_harmonic_test = []

for i in range(len(x_harmonic_test) - window_size + 1):
    window = x_harmonic_test[i:i + window_size]
    rms_values_harmonic_test.append(
        np.sqrt(np.mean(window**2))
    )

# Calculate wavelet energy
coeff_harmonic_test = pywt.wavedec(
    x_harmonic_test, 'db4', level=4
)

test_row = pd.Series({
    "150Hz_Amplitude": amp_150_test,
    "D1_Energy": np.sum(coeff_harmonic_test[-1]**2),
    "Min_Moving_RMS": min(rms_values_harmonic_test),
    "Max_Moving_RMS": max(rms_values_harmonic_test)
})

prediction = classify_disturbance(test_row)

print("Predicted disturbance:", prediction)

# %% cell 39

# Calculate moving RMS
rms_values_transient_test = []

for i in range(len(x_transient_test) - window_size + 1):
    window = x_transient_test[i:i + window_size]
    rms_values_transient_test.append(
        np.sqrt(np.mean(window**2))
    )

# Calculate Fourier spectrum
spectrum_test = np.abs(
    np.fft.rfft(x_transient_test)
) * 2 / len(x_transient_test)

frequencies_test = np.fft.rfftfreq(
    len(x_transient_test), d=1/fs
)

idx_150 = np.argmin(np.abs(frequencies_test - 150))

# Create feature row
test_row = pd.Series({
    "150Hz_Amplitude": spectrum_test[idx_150],
    "D1_Energy": d1_energy_test,
    "Min_Moving_RMS": min(rms_values_transient_test),
    "Max_Moving_RMS": max(rms_values_transient_test)
})

# Classify
prediction = classify_disturbance(test_row)

print("Predicted disturbance:", prediction)

# %% cell 69
import pandas as pd

comparison_results = []

for disturbance in ["Normal", "Sag", "Swell", "Harmonics", "Transient"]:

    # Get existing signal from dictionary
    test_signal = signals[disturbance]

    # Apply RMS detector
    rms_result = rms_detector(test_signal)

    # Apply Wavelet detector
    wavelet_result = wavelet_detector(test_signal)

    comparison_results.append({
        "Actual Class": disturbance,
        "RMS Prediction": rms_result,
        "Wavelet Prediction": wavelet_result
    })

# Create comparison table
comparison_df = pd.DataFrame(comparison_results)

print("\n========== RMS vs WAVELET COMPARISON ==========")
display(comparison_df)
