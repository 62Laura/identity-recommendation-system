"""
audio_pipeline.py -- Task 3: Sound Data Collection and Processing

Expected folder layout (REPLACE placeholders with real recordings before
final submission -- e.g. record on your phone saying "Yes, approve" and
"Confirm transaction", export as .wav):

    data/audio/<member_name>/phrase1.wav   ("Yes, approve")
    data/audio/<member_name>/phrase2.wav   ("Confirm transaction")

For each sample this script:
  1. Loads it and saves a waveform + spectrogram plot (data/audio/plots/)
  2. Applies 2+ augmentations: pitch shift, time stretch, background noise
  3. Extracts MFCCs, spectral roll-off, zero-crossing rate, RMS energy
  4. Writes everything to data/audio_features.csv
"""
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
AUDIO_DIR = BASE / "data" / "audio"
PLOT_DIR = AUDIO_DIR / "plots"
OUT_CSV = BASE / "data" / "audio_features.csv"

SR = 16000
PHRASES = {"phrase1": "Yes, approve", "phrase2": "Confirm transaction"}


def make_placeholder_audio(save_path: Path, seed: int, duration=1.5):
    """Synthesizes a distinct tone per person/phrase so the pipeline runs
    before real recordings are added. Each 'voice' = a base frequency plus
    harmonics + slight noise, so different members are distinguishable."""
    rng = np.random.RandomState(seed)
    t = np.linspace(0, duration, int(SR * duration), endpoint=False)
    base_freq = rng.uniform(110, 260)  # simulate different vocal pitches
    signal = (
        0.6 * np.sin(2 * np.pi * base_freq * t)
        + 0.3 * np.sin(2 * np.pi * base_freq * 2 * t)
        + 0.1 * np.sin(2 * np.pi * base_freq * 3 * t)
    )
    envelope = np.hanning(len(t))
    signal = signal * envelope
    signal += rng.normal(0, 0.01, len(t))
    sf.write(str(save_path), signal.astype(np.float32), SR)


def ensure_placeholder_data(members):
    for member in members:
        folder = AUDIO_DIR / member
        folder.mkdir(parents=True, exist_ok=True)
        for i, phrase_key in enumerate(PHRASES):
            path = folder / f"{phrase_key}.wav"
            if not path.exists():
                make_placeholder_audio(path, seed=hash(member + phrase_key) % (2**31))

    unauth_folder = AUDIO_DIR / "_unauthorized"
    unauth_folder.mkdir(parents=True, exist_ok=True)
    unauth_path = unauth_folder / "unknown.wav"
    if not unauth_path.exists():
        make_placeholder_audio(unauth_path, seed=777777)


def augment_audio(y: np.ndarray, sr: int):
    augmented = {}
    augmented["pitch_shift"] = librosa.effects.pitch_shift(y, sr=sr, n_steps=3)
    stretched = librosa.effects.time_stretch(y, rate=1.2)
    # pad/trim back to original length so downstream feature extraction is consistent
    if len(stretched) < len(y):
        stretched = np.pad(stretched, (0, len(y) - len(stretched)))
    else:
        stretched = stretched[: len(y)]
    augmented["time_stretch"] = stretched
    noise = y + 0.02 * np.random.randn(len(y))
    augmented["background_noise"] = noise.astype(np.float32)
    return augmented


def save_waveform_and_spectrogram(y, sr, out_prefix: Path):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    axes[0].plot(np.linspace(0, len(y) / sr, len(y)), y)
    axes[0].set_title("Waveform")
    axes[0].set_xlabel("Time (s)")

    S = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    img = librosa.display.specshow(S, sr=sr, x_axis="time", y_axis="log", ax=axes[1])
    axes[1].set_title("Spectrogram")
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")

    fig.tight_layout()
    fig.savefig(f"{out_prefix}_waveform_spectrogram.png")
    plt.close(fig)


def extract_features(y: np.ndarray, sr: int) -> dict:
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)

    feats = {f"mfcc_{i}_mean": mfccs[i].mean() for i in range(mfccs.shape[0])}
    feats.update({f"mfcc_{i}_std": mfccs[i].std() for i in range(mfccs.shape[0])})
    feats["spectral_rolloff_mean"] = rolloff.mean()
    feats["zero_crossing_rate_mean"] = zcr.mean()
    feats["rms_energy_mean"] = rms.mean()
    return feats


def build_audio_features(members, save_plots=True):
    import librosa.display  # noqa: F401 (needed for specshow)
    ensure_placeholder_data(members)
    rows = []

    all_people = members + ["_unauthorized"]
    for person in all_people:
        folder = AUDIO_DIR / person
        for wav_path in sorted(folder.glob("*.wav")):
            phrase_key = wav_path.stem
            y, sr = librosa.load(str(wav_path), sr=SR)

            if save_plots:
                save_waveform_and_spectrogram(y, sr, PLOT_DIR / f"{person}_{phrase_key}")

            variants = {"original": y, **augment_audio(y, sr)}
            for aug_name, aug_y in variants.items():
                feats = extract_features(aug_y, sr)
                feats.update({
                    "member": person,
                    "phrase": PHRASES.get(phrase_key, phrase_key),
                    "augmentation": aug_name,
                    "authorized": 0 if person == "_unauthorized" else 1,
                    "source_path": str(wav_path),
                })
                rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"Audio features written to {OUT_CSV}  shape={df.shape}")
    return df


if __name__ == "__main__":
    MEMBERS = ["member_1", "member_2", "member_3"]
    build_audio_features(MEMBERS)
