# %% cell 9
# provides tools for performing a Wavelet Transform

# !pip install PyWavelets
# %% cell 10
# WAVELET DECOMPOSITION TO ANALYZE THE SIGNAL AT DIFFERENT FREQUECY LEVEL

import pywt
import numpy as np
import matplotlib.pyplot as plt

# Generate a normal signal
A = 2
f = 50
fs = 5000
duration = 0.1

t = np.arange(0, duration, 1/fs)
x_normal = A * np.sin(2 * np.pi * f * t)

# Perform wavelet decomposition
coefficients = pywt.wavedec(x_normal, 'db4', level=4)

# Display the number of coefficient groups
print("Number of coefficient groups:", len(coefficients))

for i, coeff in enumerate(coefficients):
    print(f"Group {i}: {len(coeff)} coefficients")
# %% cell 11
# MAXIMUM ABSOLUTE WAVELET COEFFICEINT ANALYSIS

group_names = ['A4', 'D4', 'D3', 'D2', 'D1']

for name, coeff in zip(group_names, coefficients):
    print(name, "maximum absolute coefficient:",
          np.max(np.abs(coeff)))
# %% cell 13
# COMPARISON OF NORMAL AND TRANSIENT SIGNALS

# Wavelet decomposition of the normal signal
coeff_normal = pywt.wavedec(x_normal, 'db4', level=4)

# Wavelet decomposition of the signal with transient
coeff_transient = pywt.wavedec(x_transient, 'db4', level=4)

group_names = ['A4', 'D4', 'D3', 'D2', 'D1']

print("Comparison of normal and transient signals:\n")

for name, normal, disturbed in zip(
    group_names, coeff_normal, coeff_transient
):
    normal_value = np.max(np.abs(normal))
    disturbed_value = np.max(np.abs(disturbed))

    print(name)
    print("  Normal signal:", round(normal_value, 4))
    print("  Transient signal:", round(disturbed_value, 4))
# %% cell 25
# Wavelet decomposition of the voltage swell signal

coeff_swell = pywt.wavedec(x_swell, 'db4', level=4)

group_names = ['A4', 'D4', 'D3', 'D2', 'D1']

for name, coeff in zip(group_names, coeff_swell):
    print(name, np.max(np.abs(coeff)))
# %% cell 26
# Compare A4 values

normal_A4 = np.max(np.abs(coeff_normal[0]))
swell_A4 = np.max(np.abs(coeff_swell[0]))

print("Normal A4:", normal_A4)
print("Swell A4:", swell_A4)
print("A4 ratio:", swell_A4 / normal_A4)
# %% cell 35

coeff_swell_test = pywt.wavedec(
    x_swell_test, 'db4', level=4
)

d1_energy_test = np.sum(coeff_swell_test[-1]**2)

spectrum_test = np.abs(
    np.fft.rfft(x_swell_test)
) * 2 / len(x_swell_test)

frequencies_test = np.fft.rfftfreq(
    len(x_swell_test), d=1/fs
)

idx_150 = np.argmin(np.abs(frequencies_test - 150))

test_row = pd.Series({
    "RMS": np.sqrt(np.mean(x_swell_test**2)),
    "Peak_Amplitude": np.max(np.abs(x_swell_test)),
    "150Hz_Amplitude": spectrum_test[idx_150],
    "D1_Energy": d1_energy_test,
    "Min_Moving_RMS": min(rms_values_swell_test),
    "Max_Moving_RMS": max(rms_values_swell_test)
})

prediction = classify_disturbance(test_row)

print("Predicted disturbance:", prediction)

# %% cell 65
import numpy as np
import pywt

# Use the signal already generated in your project
test_signal = signal

# Apply 5-level Discrete Wavelet Transform
coefficients = pywt.wavedec(
    test_signal,
    wavelet='db4',
    level=5
)

# Separate approximation and detail coefficients
A5 = coefficients[0]
D5 = coefficients[1]
D4 = coefficients[2]
D3 = coefficients[3]
D2 = coefficients[4]
D1 = coefficients[5]

# Display coefficient information
print("========== 5-LEVEL WAVELET DECOMPOSITION ==========")

print("Wavelet: db4")
print("Decomposition Level: 5")

print("\nCoefficient lengths:")
print("A5:", len(A5))
print("D5:", len(D5))
print("D4:", len(D4))
print("D3:", len(D3))
print("D2:", len(D2))
print("D1:", len(D1))

print("\nEnergy of each coefficient:")
print("A5 Energy:", np.sum(A5**2))
print("D5 Energy:", np.sum(D5**2))
print("D4 Energy:", np.sum(D4**2))
print("D3 Energy:", np.sum(D3**2))
print("D2 Energy:", np.sum(D2**2))
print("D1 Energy:", np.sum(D1**2))
# %% cell 66
import numpy as np
import pywt

# Use the existing test signal
test_signal = signal

# SWT requires signal length divisible by 2**level
level = 5
required_length = int(np.ceil(len(test_signal) / (2**level))) * (2**level)

# Pad signal if required
padded_signal = np.pad(
    test_signal,
    (0, required_length - len(test_signal)),
    mode='symmetric'
)

# Apply 5-level Stationary Wavelet Transform
swt_coefficients = pywt.swt(
    padded_signal,
    wavelet='db4',
    level=level
)

print("========== STATIONARY WAVELET TRANSFORM ==========")
print("Wavelet: db4")
print("Decomposition Level:", level)

for i, (approx, detail) in enumerate(swt_coefficients, start=1):
    print(f"\nLevel {level-i+1}:")
    print("Approximation length:", len(approx))
    print("Detail length:", len(detail))
    print("Detail Energy:", np.sum(detail**2))
