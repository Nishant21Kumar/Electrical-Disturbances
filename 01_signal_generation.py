# %% cell 0
# GENERATION OF NORMAL SINUSOIDAL SIGNAL

# for Mathematical Calculations and signal Generation
import numpy as np
# To plot the graph
import matplotlib.pyplot as plt

# Signal parameters
# Amplitude
A = 1
# Frequency in Hz
f = 50
# Sampling Frequency in Hz
fs = 5000
# Time period in seconds
duration = 0.1


# Generate time values
t = np.arange(0, duration, 1/fs)

# Generate the sine wave
x = A * np.sin(2 * np.pi * f * t)

# Plot the signal
plt.figure(figsize=(10, 4))
plt.plot(t, x)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Normal Electrical Signal (50 Hz)")
plt.grid(True)
plt.show()
# %% cell 2
# EFFECT OF CHANGING AMPLITUDE

import numpy as np
import matplotlib.pyplot as plt

# Signal parameters
A = 2
f = 50
fs = 5000
duration = 0.1

# Generate time values
t = np.arange(0, duration, 1/fs)

# Generate the sine wave
x = A * np.sin(2 * np.pi * f * t)

# Plot the signal
plt.figure(figsize=(10, 4))
plt.plot(t, x)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Normal Electrical Signal (50 Hz)")
plt.grid(True)
plt.show()
# %% cell 3
# EFFECT OF CHANGING FREQUENCY

import numpy as np
import matplotlib.pyplot as plt

# Signal parameters
A = 2
f = 100
fs = 5000
duration = 0.1

# Generate time values
t = np.arange(0, duration, 1/fs)

# Generate the sine wave
x = A * np.sin(2 * np.pi * f * t)

# Plot the signal
plt.figure(figsize=(10, 4))
plt.plot(t, x)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Normal Electrical Signal (100 Hz)")
plt.grid(True)
plt.show()
# %% cell 4
# SELECTED INTERVAL FOR VOLTAGE SAG

# The disturbance will be intoduced between 0.04 and 0.06
disturbance = (t >= 0.04) & (t <= 0.06)

print(t[disturbance])
# %% cell 5
# VOLTAGE SAG SIMULATION
A = 1
f = 50
fs = 5000
duration = 0.1
t = np.arange(0, duration, 1/fs)
x = A * np.sin(2 * np.pi * f * t)


# Create a copy of the normal signal
x_sag = x.copy()

# Reduce the amplitude during the disturbance
x_sag[disturbance] = 0.5 * x_sag[disturbance]

plt.figure(figsize=(12, 4))
plt.plot(t, x_sag)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Electrical Signal with Voltage Sag")
plt.grid(True)
plt.show()
# %% cell 6
# COMPARISON OF VALUES OF NORMAL AND SAGGED SIGNALS

print("Normal signal maximum:", np.max(x))
print("Disturbed signal maximum:", np.max(x_sag))

print("Normal signal minimum:", np.min(x))
print("Disturbed signal minimum:", np.min(x_sag))

print("Amplitude before disturbance:",
      np.max(np.abs(x[(t < 0.04)])))

print("Amplitude during disturbance:",
      np.max(np.abs(x_sag[disturbance])))

print("Amplitude after disturbance:",
      np.max(np.abs(x_sag[t > 0.06])))
# %% cell 7
# INTRODUCED HARMONIC DISTORTION INTO THE ORIGINAL SINUSODIAL SIGNAL

import numpy as np
import matplotlib.pyplot as plt

# Signal parameters
A = 2
f = 50
fs = 5000
duration = 0.1

# Generate time values
t = np.arange(0, duration, 1/fs)

# Generate the normal signal
x_normal = A * np.sin(2 * np.pi * f * t)

# Add the third harmonic
x_harmonic = (
    A * np.sin(2 * np.pi * f * t)
    + 0.5 * np.sin(2 * np.pi * 3 * f * t)
)

# Plot both signals
plt.figure(figsize=(12, 5))

plt.plot(t, x_normal, label="Normal Signal")
plt.plot(t, x_harmonic, label="Harmonic-Distorted Signal")

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Normal Signal vs Harmonic Distortion")
plt.legend()
plt.grid(True)
plt.show()
# %% cell 12
# INTRODUCED A SHORT LIVED ELECTRICAL TRANSIENT INTO THE SIGNAL

# Copy the normal signal
x_transient = x_normal.copy()

# Introduce a short disturbance
transient_region = (t >= 0.05) & (t < 0.051)
x_transient[transient_region] += 2

# Plot the original and disturbed signals
plt.figure(figsize=(12, 5))

plt.plot(t, x_normal, label='Normal Signal')
plt.plot(t, x_transient, label='Signal with Transient')

plt.xlim(0.045, 0.055)
plt.xlabel('Time (seconds)')
plt.ylabel('Amplitude')
plt.title('Normal Signal vs Signal with a Short Transient')
plt.grid(True)
plt.legend()
plt.show()
# %% cell 22
# Voltage Swell

x_normal = A * np.sin(2 * np.pi * f * t)
x_swell = x_normal.copy()

swell_region = (t >= 0.04) & (t <= 0.06)

x_swell[swell_region] = 1.5 * x_swell[swell_region]

plt.figure(figsize=(10, 4))
plt.plot(t, x_swell)
plt.title("Voltage Swell")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()
# %% cell 32

# Generate a new sag signal with 30% amplitude reduction

x_sag_test = x_normal.copy()

sag_region_test = (t >= 0.04) & (t <= 0.06)

x_sag_test[sag_region_test] = 0.7 * x_sag_test[sag_region_test]

# Calculate moving RMS

rms_values_test = []

for i in range(len(x_sag_test) - window_size + 1):
    window = x_sag_test[i:i + window_size]
    rms_values_test.append(np.sqrt(np.mean(window**2)))

print("Minimum moving RMS:", min(rms_values_test))
print("Maximum moving RMS:", max(rms_values_test))

# %% cell 34

# Generate a new swell signal with 30% amplitude increase

x_swell_test = x_normal.copy()

swell_region_test = (t >= 0.04) & (t <= 0.06)

x_swell_test[swell_region_test] = (
    1.3 * x_swell_test[swell_region_test]
)

# Calculate moving RMS

rms_values_swell_test = []

for i in range(len(x_swell_test) - window_size + 1):
    window = x_swell_test[i:i + window_size]
    rms_values_swell_test.append(
        np.sqrt(np.mean(window**2))
    )

print("Minimum moving RMS:", min(rms_values_swell_test))
print("Maximum moving RMS:", max(rms_values_swell_test))

# %% cell 36

# Generate a new harmonic signal

x_harmonic_test = (
    2 * np.sin(2 * np.pi * 50 * t)
    + 0.3 * np.sin(2 * np.pi * 150 * t)
)

# Calculate Fourier spectrum

spectrum_test = np.abs(
    np.fft.rfft(x_harmonic_test)
) * 2 / len(x_harmonic_test)

frequencies_test = np.fft.rfftfreq(
    len(x_harmonic_test), d=1/fs
)

idx_150 = np.argmin(np.abs(frequencies_test - 150))

amp_150_test = spectrum_test[idx_150]

print("150 Hz amplitude:", amp_150_test)

# %% cell 38

# Generate a new transient signal

x_transient_test = x_normal.copy()

transient_region_test = (
    (t >= 0.05) & (t < 0.051)
)

x_transient_test[transient_region_test] += 1

# Calculate wavelet energy

coeff_transient_test = pywt.wavedec(
    x_transient_test, 'db4', level=4
)

d1_energy_test = np.sum(
    coeff_transient_test[-1]**2
)

print("D1 Energy:", d1_energy_test)

# %% cell 40

import numpy as np
import pandas as pd
import pywt

# Reproducible random variations
rng = np.random.default_rng(42)

fs = 5000
duration = 0.1
f = 50
A = 2

t = np.arange(0, duration, 1/fs)
window_size = 100

evaluation_data = []

# Generate 25 examples for each class
for class_name in ["Normal", "Sag", "Swell",
                   "Harmonics", "Transient"]:

    for i in range(25):

        # Base normal signal
        signal = A * np.sin(2 * np.pi * f * t)

        if class_name == "Sag":
            factor = rng.uniform(0.5, 0.8)
            region = (t >= 0.04) & (t <= 0.06)
            signal[region] *= factor

        elif class_name == "Swell":
            factor = rng.uniform(1.2, 1.5)
            region = (t >= 0.04) & (t <= 0.06)
            signal[region] *= factor

        elif class_name == "Harmonics":
            harmonic_amp = rng.uniform(0.25, 0.6)
            signal += harmonic_amp * np.sin(
                2 * np.pi * 150 * t
            )

        elif class_name == "Transient":
            transient_amp = rng.uniform(0.8, 1.5)
            region = (t >= 0.05) & (t < 0.051)
            signal[region] += transient_amp

        # Calculate moving RMS
        rms_values = []

        for j in range(len(signal) - window_size + 1):
            window = signal[j:j + window_size]
            rms_values.append(
                np.sqrt(np.mean(window**2))
            )

        # Wavelet decomposition
        coeff = pywt.wavedec(signal, 'db4', level=4)
        d1_energy = np.sum(coeff[-1]**2)

        # Fourier analysis
        spectrum = np.abs(np.fft.rfft(signal)) * 2 / len(signal)
        frequencies = np.fft.rfftfreq(len(signal), d=1/fs)

        idx_150 = np.argmin(np.abs(frequencies - 150))
        amp_150 = spectrum[idx_150]

        # Store features and actual class
        evaluation_data.append({
            "RMS": np.sqrt(np.mean(signal**2)),
            "Peak_Amplitude": np.max(np.abs(signal)),
            "150Hz_Amplitude": amp_150,
            "D1_Energy": d1_energy,
            "Min_Moving_RMS": min(rms_values),
            "Max_Moving_RMS": max(rms_values),
            "Actual_Class": class_name
        })

evaluation_df = pd.DataFrame(evaluation_data)

print("Dataset shape:", evaluation_df.shape)
print("\nClass distribution:")
print(evaluation_df["Actual_Class"].value_counts())

# %% cell 43
import numpy as np
import pandas as pd
import pywt

rng = np.random.default_rng(123)

fs = 5000
duration = 0.1
t = np.arange(0, duration, 1/fs)
window_size = 100

evaluation_data = []

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]

for class_name in classes:

    for i in range(25):

        # Slight variation in amplitude and frequency
        A_var = rng.uniform(1.9, 2.1)
        f_var = rng.uniform(49.5, 50.5)

        signal = A_var * np.sin(2 * np.pi * f_var * t)

        # Random disturbance timing
        start = rng.uniform(0.02, 0.055)
        event_duration = rng.uniform(0.025, 0.035)
        end = start + event_duration

        region = (t >= start) & (t < end)

        if class_name == "Sag":
            factor = rng.uniform(0.5, 0.8)
            signal[region] *= factor

        elif class_name == "Swell":
            factor = rng.uniform(1.2, 1.5)
            signal[region] *= factor

        elif class_name == "Harmonics":
            harmonic_amp = rng.uniform(0.25, 0.6)
            signal += harmonic_amp * np.sin(
                2 * np.pi * 3 * f_var * t
            )

        elif class_name == "Transient":
            transient_start = rng.uniform(0.02, 0.075)
            transient_region = (
                (t >= transient_start) &
                (t < transient_start + 0.001)
            )
            transient_amp = rng.uniform(0.8, 1.5)
            signal[transient_region] += transient_amp

        # Add small background noise to every signal
        noise_level = rng.uniform(0.005, 0.02)
        signal += rng.normal(0, noise_level, len(t))

        # Moving RMS
        rms_values = []

        for j in range(len(signal) - window_size + 1):
            window = signal[j:j + window_size]
            rms_values.append(np.sqrt(np.mean(window**2)))

        # Wavelet decomposition
        coeff = pywt.wavedec(signal, 'db4', level=4)
        d1_energy = np.sum(coeff[-1]**2)

        # Fourier analysis
        spectrum = np.abs(np.fft.rfft(signal)) * 2 / len(signal)
        frequencies = np.fft.rfftfreq(len(signal), d=1/fs)

        idx_150 = np.argmin(np.abs(frequencies - 150))
        amp_150 = spectrum[idx_150]

        # Store extracted features
        evaluation_data.append({
            "RMS": np.sqrt(np.mean(signal**2)),
            "Peak_Amplitude": np.max(np.abs(signal)),
            "150Hz_Amplitude": amp_150,
            "D1_Energy": d1_energy,
            "Min_Moving_RMS": min(rms_values),
            "Max_Moving_RMS": max(rms_values),
            "Actual_Class": class_name
        })

robust_evaluation_df = pd.DataFrame(evaluation_data)

print("Dataset shape:", robust_evaluation_df.shape)

print("\nClass distribution:")
print(robust_evaluation_df["Actual_Class"].value_counts())
# %% cell 54
import numpy as np
import pandas as pd
import pywt

# New random seed for independent testing
rng_test = np.random.default_rng(456)

fs = 5000
duration = 0.1
t = np.arange(0, duration, 1/fs)
window_size = 100

test_data = []

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]

for class_name in classes:

    for i in range(25):

        A_var = rng_test.uniform(1.9, 2.1)
        f_var = rng_test.uniform(49.5, 50.5)

        signal = A_var * np.sin(2 * np.pi * f_var * t)

        start = rng_test.uniform(0.02, 0.055)
        event_duration = rng_test.uniform(0.025, 0.035)
        end = start + event_duration

        region = (t >= start) & (t < end)

        if class_name == "Sag":
            factor = rng_test.uniform(0.5, 0.8)
            signal[region] *= factor

        elif class_name == "Swell":
            factor = rng_test.uniform(1.2, 1.5)
            signal[region] *= factor

        elif class_name == "Harmonics":
            harmonic_amp = rng_test.uniform(0.25, 0.6)
            signal += harmonic_amp * np.sin(
                2 * np.pi * 3 * f_var * t
            )

        elif class_name == "Transient":
            transient_start = rng_test.uniform(0.02, 0.075)

            transient_region = (
                (t >= transient_start) &
                (t < transient_start + 0.001)
            )

            transient_amp = rng_test.uniform(0.8, 1.5)
            signal[transient_region] += transient_amp

        # Add background noise
        noise_level = rng_test.uniform(0.005, 0.02)
        signal += rng_test.normal(0, noise_level, len(t))

        # Moving RMS
        rms_values = []

        for j in range(len(signal) - window_size + 1):
            window = signal[j:j + window_size]
            rms_values.append(np.sqrt(np.mean(window**2)))

        # Wavelet decomposition
        coeff = pywt.wavedec(signal, 'db4', level=4)
        d1_energy = np.sum(coeff[-1]**2)

        # Fourier analysis
        spectrum = np.abs(np.fft.rfft(signal)) * 2 / len(signal)
        frequencies = np.fft.rfftfreq(len(signal), d=1/fs)

        idx_150 = np.argmin(np.abs(frequencies - 150))
        amp_150 = spectrum[idx_150]

        min_rms = min(rms_values)
        max_rms = max(rms_values)

        test_data.append({
            "RMS": np.sqrt(np.mean(signal**2)),
            "Peak_Amplitude": np.max(np.abs(signal)),
            "150Hz_Amplitude": amp_150,
            "D1_Energy": d1_energy,
            "Min_Moving_RMS": min_rms,
            "Max_Moving_RMS": max_rms,
            "RMS_Range": max_rms - min_rms,
            "Actual_Class": class_name
        })

independent_test_df = pd.DataFrame(test_data)

print("Independent test dataset shape:",
      independent_test_df.shape)

print("\nClass distribution:")
print(independent_test_df["Actual_Class"].value_counts())
# %% cell 61

# Final unseen simulated test dataset

rng_final = np.random.default_rng(789)

fs = 5000
duration = 0.1
t = np.arange(0, duration, 1/fs)
window_size = 100

test_data = []

classes = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]

for class_name in classes:
    for i in range(25):

        A_var = rng_final.uniform(1.9, 2.1)
        f_var = rng_final.uniform(49.5, 50.5)

        signal = A_var * np.sin(2 * np.pi * f_var * t)

        start = rng_final.uniform(0.02, 0.055)
        event_duration = rng_final.uniform(0.025, 0.035)
        end = start + event_duration

        region = (t >= start) & (t < end)

        if class_name == "Sag":
            factor = rng_final.uniform(0.5, 0.8)
            signal[region] *= factor

        elif class_name == "Swell":
            factor = rng_final.uniform(1.2, 1.5)
            signal[region] *= factor

        elif class_name == "Harmonics":
            harmonic_amp = rng_final.uniform(0.25, 0.6)
            signal += harmonic_amp * np.sin(
                2 * np.pi * 3 * f_var * t
            )

        elif class_name == "Transient":
            transient_start = rng_final.uniform(0.02, 0.075)
            transient_region = (
                (t >= transient_start) &
                (t < transient_start + 0.001)
            )
            signal[transient_region] += rng_final.uniform(0.8, 1.5)

        # Add random noise
        noise_level = rng_final.uniform(0.005, 0.02)
        signal += rng_final.normal(0, noise_level, len(t))

        # RMS calculation
        rms = np.sqrt(np.mean(signal**2))

        rms_values = []
        for j in range(0, len(signal) - window_size + 1, window_size):
            segment = signal[j:j + window_size]
            rms_values.append(np.sqrt(np.mean(segment**2)))

        min_rms = min(rms_values)
        max_rms = max(rms_values)

        # Wavelet decomposition
        coeff = pywt.wavedec(signal, 'db4', level=4)
        d1_energy = np.sum(coeff[-1]**2)

        # FFT
        spectrum = np.abs(np.fft.rfft(signal)) * 2 / len(signal)
        frequencies = np.fft.rfftfreq(len(signal), d=1/fs)

        idx_150 = np.argmin(np.abs(frequencies - 150))
        amp_150 = spectrum[idx_150]

        test_data.append({
            "RMS": rms,
            "Peak_Amplitude": np.max(np.abs(signal)),
            "150Hz_Amplitude": amp_150,
            "D1_Energy": d1_energy,
            "Min_Moving_RMS": min_rms,
            "Max_Moving_RMS": max_rms,
            "RMS_Range": max_rms - min_rms,
            "Actual_Class": class_name
        })

final_test_df = pd.DataFrame(test_data)

print("Final test dataset shape:", final_test_df.shape)
print("\nClass distribution:")
print(final_test_df["Actual_Class"].value_counts())

