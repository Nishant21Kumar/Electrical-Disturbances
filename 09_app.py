import contextlib
import importlib
import io

import numpy as np
import pandas as pd
import streamlit as st

import matplotlib.pyplot as plt
import pywt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

main = importlib.import_module("10_main")
CLASSES = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]


st.set_page_config(page_title="Electrical Disturbance Detection", page_icon="⚡", layout="wide")


@st.cache_resource(show_spinner="Running your notebook code (first load takes a while)...")
def notebook():
    with contextlib.redirect_stdout(io.StringIO()):
        return main.run_notebook()


nb = notebook()
t, signals = nb["t"], nb["signals"]
feature_columns = nb["feature_columns"]
models = {"DWT": nb["dwt_model"], "SWT": nb["swt_model"]}
data = {"DWT": nb["combined_df"], "SWT": nb["swt_df"]}


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def table(df):
    st.dataframe(df.round(3), width="stretch")


def line(x, y, title, xlabel, ylabel="Amplitude", xlim=None):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(x, y)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=xlim)
    ax.grid(alpha=0.3)
    show(fig)


def stack(arrays):
    fig, axes = plt.subplots(6, 1, figsize=(11, 9.6))
    for ax, a, n in zip(axes, arrays, ["A5", "D5", "D4", "D3", "D2", "D1"]):
        ax.plot(a, linewidth=0.9)
        ax.set_ylabel(n)
    fig.tight_layout()
    show(fig)


def confusion(actual, predicted, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(actual, predicted, labels=CLASSES)
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
        cmap="Blues", ax=ax, colorbar=False, xticks_rotation=45)
    ax.set_title(title)
    fig.tight_layout()
    show(fig)


def swt_of(x):
    padded = np.pad(x, (0, int(np.ceil(len(x) / 32) * 32) - len(x)), mode="symmetric")
    return pywt.swt(padded, "db4", level=5)


def features_of(x, method):
    """Same nine features, in the same order, as the notebook's training loops."""
    moving = np.sqrt(np.convolve(x**2, np.ones(50) / 50, mode="valid"))
    if method == "DWT":
        details = pywt.wavedec(x, "db4", level=5)[1:]
    else:
        details = [d for _, d in swt_of(x)]
    energy = np.array([np.sum(d**2) for d in details])
    values = [np.sqrt(np.mean(x**2)), np.max(np.abs(x)), moving.min(), moving.max(),
              *(energy / energy.sum())]
    return pd.DataFrame([values], columns=feature_columns)


@st.cache_resource(show_spinner="Adding short harmonic examples...")
def live_detection_models():
    """Notebook training rows plus harmonics of varied start, length and strength.
    Used only for live detection. The Performance tab still shows the notebook's models."""
    rng = np.random.default_rng(7)
    extra = {m: [] for m in models}
    for i in range(600):
        length = rng.uniform(0.01, 0.06)
        start = rng.uniform(0, 0.1 - length)
        region = (t >= start) & (t < start + length)
        clean = signals["Normal"].copy()
        clean[region] += rng.uniform(0.3, 0.8) * np.sin(2 * np.pi * 150 * t[region])
        level = [None, 30, 20, 10, 5, 0][i % 6]
        if level is not None:
            clean = clean + rng.normal(0, np.sqrt(np.mean(clean**2) / 10**(level / 10)), len(t))
        for m in models:
            extra[m].append(features_of(clean, m))
    # The notebook rows are all noisy, so also show the models each clean signal.
    clean_rows = {m: [features_of(sig, m) for sig in signals.values()] * 30 for m in models}
    clean_labels = list(signals) * 30
    live = {}
    for m in models:
        train = data[m].drop(data[m].index[nb["test_idx"]])
        X = pd.concat([train[feature_columns], *extra[m], *clean_rows[m]], ignore_index=True)
        y = list(train["Class"]) + ["Harmonics"] * len(extra[m]) + clean_labels
        live[m] = type(models[m])(**models[m].get_params()).fit(X, y)
    return live


live_models = live_detection_models()

with st.sidebar:
    st.header("Signal configuration")
    name = st.selectbox("Electrical signal", list(signals))
    source = st.radio("Signal source", ["Project signals", "Custom signal"])
    clean = signals[name].copy()
    if source == "Custom signal" and name != "Normal":
        start, end = st.slider("Disturbance interval (s)", 0.0, 0.1,
                               {"Transient": (0.05, 0.051), "Harmonics": (0.0, 0.1)}.get(name, (0.04, 0.06)), 0.001, format="%.3f")
        region = (t >= start) & (t < end)
        normal = signals["Normal"]
        clean = normal.copy()
        if name == "Sag":
            clean[region] *= st.slider("Remaining amplitude", 0.1, 0.9, 0.5)
        elif name == "Swell":
            clean[region] *= st.slider("Amplitude multiplier", 1.1, 2.0, 1.5)
        elif name == "Harmonics":
            h = st.slider("Third harmonic amplitude", 0.1, 1.0, 0.5)
            clean[region] += h * np.sin(2 * np.pi * 150 * t[region])
        else:
            clean[region] += st.slider("Spike height", 0.5, 4.0, 2.0)
    snr = st.selectbox("Noise level (SNR in dB)", ["Clean", 30, 20, 10, 5, 0])
    seed = st.number_input("Noise seed", 0, 10000, 1)

x = clean
if snr != "Clean":
    power = np.mean(clean**2) / 10**(snr / 10)
    x = clean + np.random.default_rng(int(seed)).normal(0, np.sqrt(power), len(clean))

# Keep showing the last applied signal until the button is pressed.
apply = st.sidebar.button("Generate signal", type="primary", width="stretch")
if apply or "applied" not in st.session_state:
    st.session_state.applied = (name, snr, x)
elif st.session_state.applied[:2] != (name, snr) or not np.array_equal(st.session_state.applied[2], x):
    st.sidebar.info("Press Generate signal to apply your changes.")
name, snr, x = st.session_state.applied

st.title("⚡ Electrical Disturbance Detection System")
st.subheader("Multiresolution detection and classification of electrical disturbances")
st.markdown("**Made by Nishant Chauhan and Avantika Sisodia**")
st.warning("All results come from SIMULATED signals. They are not real-world validation.")

detected_box = st.empty()  # filled after the detectors have run

tabs = st.tabs(["Signal & FFT", "DWT & SWT", "Detection & Classification",
                "Features & Download", "Performance"])

with tabs[0]:
    line(t, x, f"{name} signal, SNR: {snr}", "Time (s)")
    freq = np.fft.rfftfreq(len(x), d=1/5000)
    spec = np.abs(np.fft.rfft(x)) * 2 / len(x)
    line(freq, spec, "FFT frequency spectrum", "Frequency (Hz)", "Magnitude", (0, 500))

with tabs[1]:
    st.subheader("Five-level DWT (db4)")
    stack(pywt.wavedec(x, "db4", level=5))
    st.subheader("Five-level SWT (db4)")
    sc = swt_of(x)
    st.caption(f"Signal padded from {len(x)} to {len(sc[0][0])} samples for SWT.")
    stack([sc[0][0]] + [d for _, d in sc])

row = {m: features_of(x, m) for m in models}

with tabs[2]:
    with contextlib.redirect_stdout(io.StringIO()):
        preds = {"RMS detector": nb["rms_detector"](x),
                 "Wavelet detector": nb["improved_wavelet_detector"](x),
                 "Hybrid detector": nb["hybrid_detector_mc"](x)}
    for m in models:
        preds[f"Random Forest ({m})"] = live_models[m].predict(row[m])[0]
    final = preds["Random Forest (SWT)"]
    confidence = live_models["SWT"].predict_proba(row["SWT"])[0].max()
    message = (f"Detected signal: **{final}** (Random Forest SWT, {confidence:.0%} of tree vote). "
               f"Selected signal: **{name}**.")
    if final == name:
        detected_box.success(message + " Result: correct.")
    else:
        detected_box.error(message + " Result: does not match.")
    for col, (method, result) in zip(st.columns(len(preds)), preds.items()):
        col.caption(method)
        col.subheader(result)
    st.write(f"Selected signal: **{name}**")
    table(pd.DataFrame({"Method": preds.keys(), "Detected signal": preds.values(),
                        "Matches selected class": ["Yes" if p == name else "No" for p in preds.values()]}))
    st.caption("The RMS detector can only output Normal, Sag or Swell. The Random Forests used here "
               "were also trained on short harmonic bursts.")
    st.subheader("Random Forest class probabilities")
    st.bar_chart(pd.DataFrame({m: live_models[m].predict_proba(row[m])[0]
                               for m in models}, index=models["DWT"].classes_), stack=False)

with tabs[3]:
    for m in row:
        st.subheader(f"{m} features of the current signal")
        table(row[m])
        st.download_button(f"Download {m} features (CSV)", row[m].assign(Selected_Class=name, SNR=snr).to_csv(index=False),
                           f"{name}_{m}_features.csv", "text/csv")
        st.download_button(f"Download full {m} dataset (CSV)", data[m].to_csv(index=False),
                           f"{m}_dataset.csv", "text/csv")

with tabs[4]:
    st.caption("Detectors: 100 Monte Carlo trials per class per SNR. Random Forest: 20% test split. "
               "Train and test data come from the same five base signals (only the noise differs), "
               "so accuracy is likely optimistic.")
    levels = st.multiselect("SNR levels (dB)", [30, 20, 10, 5, 0], [30, 20, 10, 5, 0])
    if not levels:
        st.info("Select at least one SNR level.")
        st.stop()
    test = data["DWT"].iloc[nb["test_idx"]]
    rf = pd.concat([pd.DataFrame({"Method": m, "SNR": test["SNR"].values, "Class": test["Class"].values,
                                  "Predicted": nb[f"{m.lower()}_predictions"]}) for m in models])
    rf["Correct"] = rf["Class"] == rf["Predicted"]
    rf = rf[rf["SNR"].isin(levels)]
    st.header("DWT vs SWT performance")
    for col, (m, g) in zip(st.columns(2), rf.groupby("Method")):
        col.metric(f"Random Forest ({m})", f"{g['Correct'].mean():.2%}")
    for label, key in [("SNR-wise", "SNR"), ("Class-wise", "Class")]:
        st.subheader(f"{label} classification accuracy (%)")
        acc = rf.pivot_table(index=key, columns="Method", values="Correct") * 100
        st.bar_chart(acc, stack=False)
        table(acc)

    st.subheader("Confusion matrices")
    for col, (m, g) in zip(st.columns(2), rf.groupby("Method")):
        with col:
            confusion(g["Class"], g["Predicted"], f"Random Forest ({m})")

    st.subheader("Feature importance")
    st.bar_chart(pd.DataFrame({m: models[m].feature_importances_ for m in models},
                              index=feature_columns), stack=False, horizontal=True)

    st.header("Monte Carlo detector results (%)")
    mc = nb["improved_mc_df"].rename(columns={"SNR (dB)": "SNR", "Actual Class": "Class",
                                              "RMS Correct": "RMS", "Wavelet Correct": "Wavelet"})
    hybrid = nb["hybrid_mc_df"].rename(columns={"Actual Class": "Class"})
    mc["Hybrid"] = hybrid["Correct"].astype(int).values
    mc = mc[mc["SNR"].isin(levels)]
    for key in ["SNR", "Class", ["SNR", "Class"]]:
        acc = mc.groupby(key)[["RMS", "Wavelet", "Hybrid"]].mean() * 100
        if isinstance(key, str):
            st.bar_chart(acc, stack=False)
        table(acc)
    g = hybrid[hybrid["SNR"].isin(levels)]
    confusion(g["Class"], g["Predicted Class"], "Hybrid detector")
