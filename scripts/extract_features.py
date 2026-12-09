"""
extract_features.py

Compute signal-quality features for every 10-s PPG window in the window table
(built by notebook 02), and save them as one CSV ready for modeling.

Features (same ideas as notebook 03, plus a few classic quality indices):
    skew, kurt       shape of the waveform (lopsidedness, spikiness)
    zcr              zero-crossing rate: how often the filtered signal crosses zero
    spec_entropy     how spread out the power spectrum is (0 = one pure tone, 1 = white noise)
    spec_conc        share of power at the heart rate and its first 3 harmonics
    n_beats          number of pulse peaks found
    ppg_hr           heart rate from PPG peaks (bpm)
    ibi_cv           variability of the time between beats (std / mean)
    template_corr    how alike the beats are (mean correlation with the average beat)
    template_corr_trim  same, but each beat snippet's tail is cut so it stops before the
                     closest next beat (fixes the overlap problem at high / irregular heart rates)
    hr_err           |PPG heart rate - ECG heart rate|, only where the ECG is usable
    nan_frac         share of missing samples in the raw window

Every window also gets a `status` column: "ok", or the reason its features are missing.

Run from the project root (ppg-signal-quality-ml/):
    # quick test on 300 random segments (~1 min)
    python scripts/extract_features.py --limit 300

    # the full run
    python scripts/extract_features.py

    # full run with template_corr_trim, saved next to the old file (used by notebook 06)
    python scripts/extract_features.py --out data/processed/features_p00_5perfold_2af_v2.csv
"""

import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.stats import kurtosis, skew

RAW_DIR = Path("data") / "raw"
PROCESSED_DIR = Path("data") / "processed"
DEFAULT_WINDOWS = PROCESSED_DIR / "windows_p00_5perfold_2af.csv"

FS = 125
B, A = butter(3, [0.5, 8], btype="band", fs=FS)   # keep the "heartbeat channel"
PRE, POST = int(0.25 * FS), int(0.45 * FS)         # beat snippet around each peak

FEATURE_COLS = ["skew", "kurt", "zcr", "spec_entropy", "spec_conc", "n_beats",
                "ppg_hr", "ibi_cv", "template_corr", "template_corr_trim", "hr_err", "nan_frac"]


# ---------------------------------------------------------------------------
# Feature computation for one window
# ---------------------------------------------------------------------------
def trimmed_template_corr(y, peaks):
    """Beat similarity with the snippet's tail cut so it stops before the closest next beat.

    The fixed snippet runs 0.45 s past each peak. The next beat's upstroke starts ~0.2 s
    before its peak, so when beats are close together the snippet catches part of the next
    beat. Here the tail is shortened to (shortest beat gap - 0.2 s), kept between 0.15 and 0.45 s.
    Same logic as trimmed_corr in notebook 05.
    """
    if len(peaks) < 4:
        return np.nan
    gap = np.min(np.diff(peaks)) / FS
    post = int(np.clip(gap - 0.2, 0.15, 0.45) * FS)
    pk = peaks[(peaks >= PRE) & (peaks < len(y) - post)]
    if len(pk) < 3:
        return np.nan
    beats = np.array([y[k - PRE:k + post] for k in pk])
    tmpl = beats.mean(axis=0)
    return float(np.mean([np.corrcoef(b, tmpl)[0, 1] for b in beats]))


def window_features(raw, ecg_hr, ecg_usable):
    """raw: one 10-s PLETH window (1250 samples). Returns (features dict, status)."""
    out = dict.fromkeys(FEATURE_COLS, np.nan)
    out["nan_frac"] = float(np.isnan(raw).mean())

    if out["nan_frac"] > 0.5:
        return out, "too_many_missing"
    x = pd.Series(raw).interpolate(limit_direction="both").to_numpy()
    if np.std(x) < 1e-8:
        return out, "flat"

    # Clean: band-pass filter, then z-score
    y = filtfilt(B, A, x)
    y = (y - y.mean()) / (y.std() + 1e-8)

    out["skew"] = float(skew(y))
    out["kurt"] = float(kurtosis(y))
    out["zcr"] = float(np.mean(np.diff(np.sign(y)) != 0))

    # Spectrum (0.5-8 Hz)
    f, p = welch(y, fs=FS, nperseg=len(y), window="hann")
    band = (f >= 0.5) & (f <= 8)
    pb = p[band] / p[band].sum()
    out["spec_entropy"] = float(-(pb * np.log(pb + 1e-12)).sum() / np.log(len(pb)))

    # Beats
    all_peaks, _ = find_peaks(y, distance=int(0.33 * FS), prominence=0.5)
    peaks = all_peaks[(all_peaks >= PRE) & (all_peaks < len(y) - POST)]
    out["n_beats"] = len(peaks)
    if len(peaks) < 3:
        return out, "too_few_beats"

    ibi = np.diff(peaks) / FS
    out["ppg_hr"] = float(60 / np.median(ibi))
    out["ibi_cv"] = float(ibi.std() / ibi.mean())

    beats = np.array([y[k - PRE:k + POST] for k in peaks])
    tmpl = beats.mean(axis=0)
    out["template_corr"] = float(np.mean([np.corrcoef(b, tmpl)[0, 1] for b in beats]))
    out["template_corr_trim"] = trimmed_template_corr(y, all_peaks)

    f0 = out["ppg_hr"] / 60
    near = np.zeros_like(f, dtype=bool)
    for k in (1, 2, 3):
        near |= np.abs(f - k * f0) <= 0.2
    out["spec_conc"] = float(p[band & near].sum() / p[band].sum())

    if ecg_usable and np.isfinite(ecg_hr):
        out["hr_err"] = float(abs(out["ppg_hr"] - ecg_hr))

    return out, "ok"


# ---------------------------------------------------------------------------
# One 30-s segment: read the file once, then do its windows
# ---------------------------------------------------------------------------
def process_segment(task):
    folder_path, rows = task      # rows: [(index, start, end, ecg_hr, ecg_usable), ...]
    warnings.simplefilter("ignore", RuntimeWarning)
    try:
        rec = wfdb.rdrecord(str(RAW_DIR / folder_path), channel_names=["PLETH"])
        sig = rec.p_signal[:, 0].astype(float)
        if rec.fs != FS:
            return [(idx, {}, f"wrong_fs_{rec.fs}") for idx, *_ in rows]
    except Exception as e:
        return [(idx, {}, f"read_error: {type(e).__name__}") for idx, *_ in rows]

    results = []
    for idx, start, end, ecg_hr, ecg_usable in rows:
        try:
            feats, status = window_features(sig[start:end], ecg_hr, ecg_usable)
        except Exception as e:
            feats, status = {}, f"error: {type(e).__name__}"
        results.append((idx, feats, status))
    return results


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Compute PPG quality features for every window.")
    parser.add_argument("--windows", default=str(DEFAULT_WINDOWS), help="Window table CSV from notebook 02")
    parser.add_argument("--out", default=None, help="Output CSV (default: features_<same name>.csv)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process this many random segments (quick test)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="Parallel processes (default: all CPU cores but one)")
    args = parser.parse_args()

    win_path = Path(args.windows)
    win = pd.read_csv(win_path, dtype={"signal_file_name": str})
    print(f"Loaded {len(win):,} windows from {win_path}")

    if args.limit:
        keep = win["folder_path"].drop_duplicates().sample(n=min(args.limit, win["folder_path"].nunique()),
                                                            random_state=0)
        win = win[win["folder_path"].isin(keep)]
        print(f"--limit: testing on {len(keep):,} segments ({len(win):,} windows)")

    out_path = Path(args.out) if args.out else \
        win_path.with_name(win_path.name.replace("windows_", "features_")
                           .replace(".csv", "_test.csv" if args.limit else ".csv"))

    # One task per segment file
    tasks = [
        (fp, list(zip(g.index, g["start_sample"], g["end_sample"], g["ecg_hr"], g["ecg_usable"].astype(bool))))
        for fp, g in win.groupby("folder_path", sort=False)
    ]
    print(f"Processing {len(tasks):,} segment files with {args.workers} worker(s)...")

    t0 = time.time()
    feats, status = {}, {}
    step = max(1, len(tasks) // 20)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, results in enumerate(pool.map(process_segment, tasks, chunksize=64), 1):
            for idx, f, s in results:
                feats[idx] = f
                status[idx] = s
            if i % step == 0 or i == len(tasks):
                el = time.time() - t0
                eta = el / i * (len(tasks) - i)
                print(f"  {i:,}/{len(tasks):,} segments  ({100 * i / len(tasks):.0f}%)  "
                      f"elapsed {el / 60:.1f} min, ~{eta / 60:.1f} min left")

    F = pd.DataFrame.from_dict(feats, orient="index").reindex(columns=FEATURE_COLS)
    out = win.join(F)
    out["status"] = pd.Series(status)

    out.to_csv(out_path, index=False)
    print(f"\nSaved {len(out):,} rows to {out_path}  ({(time.time() - t0) / 60:.1f} min)")

    # ---- Summary ----
    print("\nStatus counts:")
    print(out["status"].value_counts().to_string())

    print("\nMissing values per feature (%):")
    print((100 * out[FEATURE_COLS].isna().mean()).round(1).to_string())

    print("\nMedian of each feature, good (label 0) vs low (label 1):")
    print(out.groupby("label")[FEATURE_COLS].median().T.round(3).to_string())


if __name__ == "__main__":
    main()