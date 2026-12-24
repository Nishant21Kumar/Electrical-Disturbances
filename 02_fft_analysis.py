# %% cell 8
# FOURIER TRANSFORM TO IDNETITY THE FREQUENCY COMPONENT

# Calculate the Fourier Transform
X = np.fft.rfft(x_harmonic)

# Calculate the corresponding frequencies
frequencies = np.fft.rfftfreq(len(x_harmonic), d=1/fs)

# Calculate the magnitude spectrum
magnitude = np.abs(X) / len(x_harmonic)

# Plot the frequency spectrum
plt.figure(figsize=(10, 4))
plt.plot(frequencies, magnitude)
plt.xlim(0, 300)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.title("Frequency Spectrum of Harmonic-Distorted Signal")
plt.grid(True)
plt.show()
