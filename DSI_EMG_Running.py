print("STEP 0: Python script started", flush=True)

import os
import re
import time
import traceback
import subprocess
import platform
import json
print("STEP 1: imported standard-library modules", flush=True)

import numpy as np
print("STEP 2: imported NumPy", flush=True)

import pandas as pd
print("STEP 3: imported pandas", flush=True)

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend: saves plots without opening windows.
print("STEP 4: selected Matplotlib Agg backend", flush=True)

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
print("STEP 5: imported Matplotlib", flush=True)

from scipy.signal import butter, filtfilt, find_peaks
print("STEP 6: imported SciPy", flush=True)

from matplotlib.backends.backend_pdf import PdfPages
from openpyxl.styles import PatternFill
print("STEP 7: imported PDF and Excel helpers", flush=True)


def step(message):
    """Print a timestamped progress message immediately."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _show_unhandled_exception(exc_type, exc_value, exc_traceback):
    print("\n" + "!" * 80, flush=True)
    print("PROGRAM STOPPED BECAUSE OF AN ERROR", flush=True)
    print("!" * 80, flush=True)
    traceback.print_exception(exc_type, exc_value, exc_traceback)
    print("!" * 80, flush=True)


import sys
sys.excepthook = _show_unhandled_exception


# ============================================================
# User settings
# ============================================================

# The input file will be selected from a popup window after the script starts.
# On macOS, the script falls back to a native Finder-style chooser if needed.

FS = 1000  # EMG sample rate (Hz). Temperature is natively ~1 Hz in the DSI file
           # but is upsampled/repeated to FS in the ASCII export.

# Running time window in the original data clock time.
# RUNNING_START_TIME accepts "HH:MM" or "HH:MM:SS".
# RUNNING_DURATION examples:
#   "36:24"      means 36 min 24 sec
#   "36m24s"     means 36 min 24 sec
#   "36 min 24 s"
#   "36.4"       means 36.4 min
# Set either one to None if you do not want to mark a running period.
RUNNING_START_TIME = "00:00:00"
RUNNING_DURATION = "00:00"

# Color used for the "running" period in plots; the "not running" trace uses gray/brown.
RUNNING_COLOR = "steelblue"
RUNNING_COLOR_INTEGRATED = "darkgreen"
NOT_RUNNING_COLOR = "gray"
NOT_RUNNING_COLOR_INTEGRATED = "saddlebrown"

# ---- Filtering ----
HIGHPASS_HZ = 300          # 300 Hz high-pass on the raw diaphragm EMG channel
FILTER_ORDER = 4

# ---- Shock-artifact detection ----
# The artifact threshold and peak prominence are NOT fixed uV values, because
# absolute EMG amplitude varies a lot between animals/electrodes/recordings
# (impedance, placement, amplifier gain, etc). Instead they are expressed as
# multiples of that recording's own noise floor (a robust SD estimated from
# the high-pass filtered signal, see estimate_noise_floor() below), so the
# same settings should generalize across different sessions and animals.
# These two multipliers were calibrated against two different animals'
# recordings (one with very large shock artifacts that clip the amplifier,
# one with comparatively smaller/weaker artifacts), and chosen so that both
# animals' shocks are reliably excluded without also excluding real large
# breaths. If a new recording still shows large un-excluded events being
# counted as breaths (visually much bigger than the surrounding baseline
# breathing, but not shaded blue), lower ARTIFACT_SD_MULTIPLIER further.
ARTIFACT_SD_MULTIPLIER = 100        # artifact threshold = this x noise floor
PEAK_PROMINENCE_SD_MULTIPLIER = 0.5  # peak prominence   = this x noise floor

PRE_PAD_MS = 130              # exclusion padding added BEFORE each flagged run
POST_PAD_MS = 130             # exclusion padding added AFTER each flagged run

# ---- Integrated EMG (rectify + moving-average envelope) ----
INTEGRATION_WINDOW_MS = 50

# ---- Breath (peak) detection on the integrated EMG ----
MIN_BREATH_DISTANCE_SEC = 0.08

# ---- BPM calculation ----
# A 1-minute window needs at least this many "clean" (non-artifact) seconds
# before a BPM value is reported for it; otherwise the value is NaN.
MIN_GOOD_SECONDS_FOR_BPM = 10

# ---- PDF strip-chart layout ----
ROW_SECONDS = 20     # each row of the QC PDF shows this many seconds
ROWS_PER_PAGE = 6    # rows stacked per PDF page

# ---- Full-resolution integrated EMG trace export (Running Start / Stop, +/-10 min) ----
# The trace is exported at the native 1000 Hz sample rate by default (every sample
# of the integrated EMG envelope), so nothing is thrown away and it can be re-plotted
# breath-by-breath in another program. A 20-minute window at 1000 Hz is about
# 1.2 million rows, which CSV handles fine but Excel cannot (its row limit is
# 1,048,576), so this trace is exported as CSV only.
# If you want a smaller file and don't need every single sample (e.g. the 50 ms
# integration window already smooths the signal, so keeping 1 in every 5-10 samples
# loses essentially no real information), raise TRACE_EXPORT_DOWNSAMPLE_FACTOR,
# e.g. 5 keeps every 5th sample (200 Hz effective), 10 keeps every 10th (100 Hz).
TRACE_EXPORT_DOWNSAMPLE_FACTOR = 1

# ---- Which raw column holds which signal ----
# Column order in the DSI ASCII export: Time, <col1>, <col2>
EMG_COLUMN_INDEX = 1
TEMP_COLUMN_INDEX = 2

step("User settings loaded")
step(f"RUNNING_START_TIME = {RUNNING_START_TIME}")
step(f"RUNNING_DURATION = {RUNNING_DURATION}")
step(f"HIGHPASS_HZ = {HIGHPASS_HZ}")
step(f"ARTIFACT_SD_MULTIPLIER = {ARTIFACT_SD_MULTIPLIER}, PEAK_PROMINENCE_SD_MULTIPLIER = {PEAK_PROMINENCE_SD_MULTIPLIER}")
step("(the actual uV thresholds are derived per-recording from its own noise floor - see below once the file is loaded)")
step(f"PRE_PAD_MS = {PRE_PAD_MS}, POST_PAD_MS = {POST_PAD_MS}")


# ============================================================
# Remembering the last folder used in the file-selection popup
# ============================================================
# The popup starts in whatever folder was used last time (saved to a small
# config file in the user's home directory), instead of always starting at
# Desktop. If the config file doesn't exist yet (first run) or the saved
# folder no longer exists, it falls back to Desktop.

LAST_DIR_CONFIG_PATH = os.path.join(
    os.path.expanduser("~"), ".diaphragm_emg_script_last_dir.json"
)


def load_last_used_dir():
    """Return the last-used folder, or the Desktop if none is saved/valid."""
    fallback_dir = os.path.expanduser("~/Desktop")

    try:
        with open(LAST_DIR_CONFIG_PATH, "r", encoding="utf-8") as f:
            saved = json.load(f)
        saved_dir = saved.get("last_dir", "")
        if saved_dir and os.path.isdir(saved_dir):
            return saved_dir
    except Exception:
        pass

    return fallback_dir


def save_last_used_dir(folder_path):
    """Persist the folder a file was just selected from, for next time."""
    try:
        with open(LAST_DIR_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"last_dir": folder_path}, f)
    except Exception as exc:
        # Not being able to remember the folder should never stop the analysis.
        step(f"Note: could not save last-used folder ({type(exc).__name__}: {exc})")


# ============================================================
# File selection (same pattern as the ECG script)
# ============================================================

def select_input_file():
    """Open a file-selection popup and return the selected path."""
    step("STEP 8A: preparing the file-selection popup")
    tkinter_error = None
    start_dir = load_last_used_dir()
    step(f"STEP 8A2: popup will open in last-used folder: {start_dir}")

    try:
        step("STEP 8B: trying the Tkinter file-selection window")
        from tkinter import Tk, filedialog

        root = Tk()
        # Center a small (invisible-looking) root window on the primary
        # screen before opening the dialog. Many window managers position
        # the file dialog relative to its parent window, so without this
        # the dialog can appear in a corner (its default/last-used spot)
        # instead of the middle of the screen.
        root.update_idletasks()
        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()
        window_w, window_h = 1, 1
        pos_x = (screen_w // 2) - (window_w // 2)
        pos_y = (screen_h // 2) - (window_h // 2)
        root.geometry(f"{window_w}x{window_h}+{pos_x}+{pos_y}")
        root.update_idletasks()

        try:
            root.attributes("-topmost", True)
            root.attributes("-alpha", 0.0)  # keep the 1x1 root window invisible
            root.lift()
            root.focus_force()
            root.update()
        except Exception:
            pass

        selected_path = filedialog.askopenfilename(
            parent=root,
            title="Select DSI ASCII File (diaphragm EMG + temperature)",
            initialdir=start_dir,
            filetypes=[
                ("DSI ASCII files", "*.ascii"),
                ("ASCII and text files", "*.ascii *.asc *.txt *.csv"),
                ("All files", "*.*"),
            ],
        )

        try:
            root.destroy()
        except Exception:
            pass

        if selected_path:
            step("STEP 8C: file selected with Tkinter")
            save_last_used_dir(os.path.dirname(os.path.abspath(selected_path)))
            return selected_path

        step("STEP 8C: Tkinter dialog was cancelled or returned no file")

    except Exception as exc:
        tkinter_error = exc
        step(f"STEP 8C: Tkinter popup failed: {type(exc).__name__}: {exc}")

    if platform.system() == "Darwin":
        step("STEP 8D: trying the native macOS file-selection window")

        # "default location" tells the native Finder-style dialog which
        # folder to open in, so it also remembers the last-used folder.
        apple_script = (
            'try\n'
            f'set defaultFolder to POSIX file "{start_dir}"\n'
            'set selectedFile to choose file with prompt "Select DSI ASCII File" default location defaultFolder\n'
            'return POSIX path of selectedFile\n'
            'on error number -128\n'
            'return ""\n'
            'end try'
        )

        try:
            result = subprocess.run(
                ["osascript", "-e", apple_script],
                capture_output=True,
                text=True,
                check=False,
            )
            selected_path = result.stdout.strip()

            if selected_path:
                step("STEP 8E: file selected with the native macOS dialog")
                save_last_used_dir(os.path.dirname(os.path.abspath(selected_path)))
                return selected_path

            if result.stderr.strip():
                step(f"STEP 8E: macOS dialog message: {result.stderr.strip()}")
            else:
                step("STEP 8E: native macOS dialog was cancelled")

        except Exception as exc:
            step(f"STEP 8E: native macOS popup failed: {type(exc).__name__}: {exc}")

    if tkinter_error is not None:
        step("Both popup methods failed; see the Tkinter error above")

    return ""


def find_data_start_line(file_path):
    header_lines = []
    data_start_line = None

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            stripped = line.rstrip()

            if stripped.startswith("Time"):
                data_start_line = i
                break

            header_lines.append(stripped)

    if data_start_line is None:
        raise ValueError("Could not find data header line starting with 'Time'.")

    return data_start_line, header_lines


# ============================================================
# Filtering and artifact masking
# ============================================================

def highpass_filter(signal, fs, cutoff_hz, order=4):
    nyquist = fs / 2
    b, a = butter(order, cutoff_hz / nyquist, btype="highpass")
    return filtfilt(b, a, signal)


def robust_sd(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return 1.4826 * mad


def estimate_noise_floor(emg_filtered, initial_reject_mult=10, iterations=2):
    """
    Iteratively estimate the 'quiet baseline' noise level of the high-pass
    filtered EMG signal, so that large excursions (shocks, big movements)
    don't inflate the estimate. This is what the artifact threshold and
    peak-prominence settings are scaled against, instead of a fixed uV value.
    """
    rsd = robust_sd(emg_filtered)
    for _ in range(iterations):
        clean = emg_filtered[np.abs(emg_filtered) < initial_reject_mult * rsd]
        if len(clean) < 100:
            break
        rsd = robust_sd(clean)
    return rsd


def dilate_runs(mask, pre_samples, post_samples):
    """
    Expand every contiguous True run in `mask` by pre_samples backward and
    post_samples forward. This is a run-based (not per-sample) implementation,
    so it stays fast even on multi-million-sample arrays as long as the number
    of separate artifact events is reasonable.
    """
    n = len(mask)
    out = np.zeros(n, dtype=bool)

    if not mask.any():
        return out

    padded = np.concatenate(([False], mask, [False])).astype(int)
    diff = np.diff(padded)
    starts = np.where(diff == 1)[0]      # first True index of each run
    ends = np.where(diff == -1)[0]       # first False index after each run

    for s, e in zip(starts, ends):
        lo = max(0, s - pre_samples)
        hi = min(n, e + post_samples)
        out[lo:hi] = True

    return out


def make_artifact_mask(emg_filtered, fs, threshold_uv, pre_ms, post_ms):
    is_over_threshold = np.abs(emg_filtered) > threshold_uv
    pre_samples = int(round(pre_ms / 1000 * fs))
    post_samples = int(round(post_ms / 1000 * fs))
    mask = dilate_runs(is_over_threshold, pre_samples, post_samples)
    return mask, is_over_threshold


# ============================================================
# Integrated EMG and breath detection
# ============================================================

def compute_integrated_emg(emg_filtered, artifact_mask, fs, window_ms):
    """
    Full-wave rectify the high-pass EMG, then smooth with a moving-average
    window to get an envelope ("integrated EMG"). Samples inside the artifact
    mask are excluded from the smoothing so shock energy cannot leak into
    nearby valid points.
    """
    rectified = np.abs(emg_filtered)
    rectified_for_sum = np.where(artifact_mask, 0.0, rectified)
    valid = (~artifact_mask).astype(float)

    win_samples = max(1, int(round(window_ms / 1000 * fs)))
    kernel = np.ones(win_samples)

    sums = np.convolve(rectified_for_sum, kernel, mode="same")
    counts = np.convolve(valid, kernel, mode="same")

    with np.errstate(invalid="ignore", divide="ignore"):
        integrated = sums / counts
    integrated[counts == 0] = 0.0

    integrated_display = integrated.copy()
    integrated_display[artifact_mask] = np.nan

    return integrated, integrated_display


def detect_breaths(integrated, artifact_mask, fs, prominence_uv, min_distance_sec):
    signal_for_peaks = integrated.copy()
    signal_for_peaks[artifact_mask] = 0.0

    min_distance_samples = int(round(min_distance_sec * fs))
    peaks, _ = find_peaks(
        signal_for_peaks,
        distance=min_distance_samples,
        prominence=prominence_uv,
    )

    valid = ~artifact_mask
    peaks = peaks[valid[peaks]]
    return peaks


# ============================================================
# Self-diagnostics: automatic parameter sanity checks
# ============================================================
# These settings (ARTIFACT_SD_MULTIPLIER, PEAK_PROMINENCE_SD_MULTIPLIER) were
# validated on two different animals with quite different signal-to-noise
# characteristics, but nothing guarantees they generalize perfectly to every
# future animal/electrode. Instead of requiring a human to eyeball every QC
# PDF page, the checks below flag the two failure modes seen so far so they
# show up automatically in the printed log and in a QC warnings file.

OUTLIER_BREATH_RATIO = 8          # a "breath" this many x the median breath height
                                   # is probably an under-excluded artifact, not a
                                   # real breath
OUTLIER_BREATH_WARN_FRACTION = 0.01   # warn if more than this fraction of all
                                       # detected breaths are outliers
PLAUSIBLE_MIN_BPM = 50             # sanity bounds on breathing rate; if the
PLAUSIBLE_MAX_BPM = 900            # median clean-minute BPM falls outside this,
                                   # detection is probably mis-tuned rather than
                                   # reflecting real physiology


def find_outlier_breaths(integrated, breath_peaks, ratio=OUTLIER_BREATH_RATIO):
    """
    Flag detected 'breaths' whose integrated-EMG height is many times the
    median breath height for this recording. A real breath population should
    be fairly tight in amplitude; a handful of breaths that are 8x+ bigger
    than the typical breath are much more likely to be large events that
    slipped under the artifact threshold (see ARTIFACT_SD_MULTIPLIER) than
    genuine extra-deep breaths.
    """
    if len(breath_peaks) < 10:
        return np.array([], dtype=int), np.nan
    heights = integrated[breath_peaks]
    median_height = np.median(heights)
    if median_height <= 0:
        return np.array([], dtype=int), np.nan
    outliers = breath_peaks[heights > ratio * median_height]
    return outliers, median_height


def run_parameter_self_check(integrated, breath_peaks, minute_bpm_df, segment_start_datetime, fs):
    """
    Runs both automatic checks and returns a list of human-readable warning
    strings (empty list if nothing looks off).
    """
    warnings = []

    outliers, median_height = find_outlier_breaths(integrated, breath_peaks)
    n_breaths = max(len(breath_peaks), 1)
    outlier_fraction = len(outliers) / n_breaths

    print(f"\nSelf-check: outlier breaths (>{OUTLIER_BREATH_RATIO}x median height): "
          f"{len(outliers)} / {len(breath_peaks)} ({100*outlier_fraction:.2f}%)")

    if outlier_fraction > OUTLIER_BREATH_WARN_FRACTION:
        example_times = segment_start_datetime + pd.to_timedelta(outliers[:5] / fs, unit="s")
        example_str = ", ".join(t.strftime("%H:%M:%S") for t in example_times)
        warnings.append(
            f"{len(outliers)} of {len(breath_peaks)} detected breaths ({100*outlier_fraction:.2f}%) "
            f"are more than {OUTLIER_BREATH_RATIO}x the median breath height. This usually means some "
            f"large non-respiratory events (shocks/movement) are slipping under the artifact threshold "
            f"and being counted as huge 'breaths'. Consider lowering ARTIFACT_SD_MULTIPLIER "
            f"(currently {ARTIFACT_SD_MULTIPLIER}). First few example times: {example_str}"
        )

    clean_bpm = minute_bpm_df.loc[minute_bpm_df["good_seconds"] >= 30, "bpm"].dropna()
    if len(clean_bpm) >= 5:
        median_bpm = clean_bpm.median()
        print(f"Self-check: median clean-minute BPM = {median_bpm:.1f} "
              f"(plausible range {PLAUSIBLE_MIN_BPM}-{PLAUSIBLE_MAX_BPM})")
        if median_bpm < PLAUSIBLE_MIN_BPM or median_bpm > PLAUSIBLE_MAX_BPM:
            warnings.append(
                f"Median clean-minute BPM is {median_bpm:.1f}, outside the plausible "
                f"{PLAUSIBLE_MIN_BPM}-{PLAUSIBLE_MAX_BPM} range for a mouse. If this looks too LOW, "
                f"try lowering PEAK_PROMINENCE_SD_MULTIPLIER (currently {PEAK_PROMINENCE_SD_MULTIPLIER}) "
                f"so smaller real breaths are no longer excluded. If too HIGH, breaths may be double-counted; "
                f"try raising it."
            )

    if warnings:
        print("\n" + "!" * 80)
        print("PARAMETER SELF-CHECK WARNINGS (see output folder for details)")
        for w in warnings:
            print("- " + w)
        print("!" * 80)
    else:
        print("Self-check: no warnings - detection looks consistent for this recording.")

    return warnings


# ============================================================
# Temperature: real samples only, no interpolation
# ============================================================

def extract_real_temperature_samples(temp_raw, time_sec):
    """
    The DSI ASCII export repeats each real ~1 Hz temperature reading across
    many upsampled rows. This pulls out only the first row of each repeated
    block (i.e. the genuine sensor reading), and drops invalid ('x') rows.
    No interpolation or smoothing is applied.
    """
    valid = ~np.isnan(temp_raw)

    changed = np.empty(len(temp_raw), dtype=bool)
    changed[0] = True
    with np.errstate(invalid="ignore"):
        changed[1:] = temp_raw[1:] != temp_raw[:-1]
    # A transition into/out of NaN always counts as "changed"; a transition
    # between two NaNs should not be treated as a new sample.
    both_nan = np.isnan(temp_raw[1:]) & np.isnan(temp_raw[:-1])
    changed[1:] = changed[1:] & ~both_nan

    real_sample_idx = np.where(changed & valid)[0]
    return time_sec[real_sample_idx], temp_raw[real_sample_idx]


# ============================================================
# Per-minute BPM over the whole recording
# ============================================================

def calculate_minute_bpm(breath_times, valid_mask, fs, total_duration_sec, segment_start_datetime):
    rows = []
    number_of_minutes = int(np.ceil(total_duration_sec / 60))

    for minute_idx in range(number_of_minutes):
        start_sec = minute_idx * 60
        end_sec = min((minute_idx + 1) * 60, total_duration_sec)

        start_idx = int(start_sec * fs)
        end_idx = min(int(end_sec * fs), len(valid_mask))

        good_seconds = np.sum(valid_mask[start_idx:end_idx]) / fs

        breaths_in_minute = breath_times[
            (breath_times >= start_sec) & (breath_times < end_sec)
        ]

        if good_seconds >= MIN_GOOD_SECONDS_FOR_BPM:
            bpm = len(breaths_in_minute) / good_seconds * 60
        else:
            bpm = np.nan

        real_data_time = segment_start_datetime + pd.to_timedelta(start_sec, unit="s")

        rows.append({
            "real_data_time": real_data_time,
            "bpm": bpm,
            "minute": minute_idx + 1,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "good_seconds": good_seconds,
            "bad_seconds": (end_sec - start_sec) - good_seconds,
            "breath_count": len(breaths_in_minute),
        })

    return pd.DataFrame(rows)


# ============================================================
# Running start/stop time parsing (same pattern as the ECG script)
# ============================================================

def parse_duration_to_seconds(text):
    if text is None:
        return None

    text = str(text).strip().lower()
    if text == "":
        return None

    if ":" in text:
        parts = text.split(":")
        if len(parts) == 2:
            minutes = float(parts[0])
            seconds = float(parts[1])
            return minutes * 60 + seconds
        elif len(parts) == 3:
            hours = float(parts[0])
            minutes = float(parts[1])
            seconds = float(parts[2])
            return hours * 3600 + minutes * 60 + seconds
        else:
            raise ValueError(f"Could not parse RUNNING_DURATION: {text}")

    minute_match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(m|min|minute|minutes|分钟)", text)
    second_match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(s|sec|second|seconds|秒)", text)

    total_seconds = 0
    if minute_match:
        total_seconds += float(minute_match.group(1)) * 60
    if second_match:
        total_seconds += float(second_match.group(1))

    if total_seconds > 0:
        return total_seconds

    return float(text) * 60


def get_running_interval(segment_start_datetime):
    """
    Convert RUNNING_START_TIME and RUNNING_DURATION to real datetimes.
    RUNNING_START_TIME accepts "HH:MM" or "HH:MM:SS".
    """
    if RUNNING_START_TIME is None or RUNNING_DURATION is None:
        return None, None

    date0 = segment_start_datetime.date()
    time_format = "%H:%M:%S" if RUNNING_START_TIME.count(":") == 2 else "%H:%M"

    running_start_dt = pd.to_datetime(
        f"{date0} {RUNNING_START_TIME}",
        format=f"%Y-%m-%d {time_format}"
    )

    running_duration_seconds = parse_duration_to_seconds(RUNNING_DURATION)
    running_end_dt = running_start_dt + pd.to_timedelta(running_duration_seconds, unit="s")

    return running_start_dt, running_end_dt


def add_running_flag(minute_df, running_start_dt, running_end_dt):
    minute_df = minute_df.copy()
    if running_start_dt is None or running_end_dt is None:
        minute_df["is_running"] = False
    else:
        minute_df["is_running"] = (
            (minute_df["real_data_time"] >= running_start_dt) &
            (minute_df["real_data_time"] < running_end_dt)
        )
    return minute_df


# ============================================================
# Event-aligned BPM (+/- N minutes around running start / running stop)
# ============================================================

def calculate_event_aligned_bpm(
    breath_times, valid_mask, fs, total_duration_sec, event_sec,
    minutes_before=10, minutes_after=10
):
    rows = []

    for relative_minute in range(-minutes_before, minutes_after):
        start_sec = event_sec + relative_minute * 60
        end_sec = start_sec + 60

        full_window_available = start_sec >= 0 and end_sec <= total_duration_sec
        clipped_start_sec = max(0.0, start_sec)
        clipped_end_sec = min(float(total_duration_sec), end_sec)

        if clipped_end_sec <= clipped_start_sec:
            good_seconds = 0.0
            breath_count = 0
            bpm = np.nan
        else:
            start_idx = max(0, int(np.floor(clipped_start_sec * fs)))
            end_idx = min(len(valid_mask), int(np.ceil(clipped_end_sec * fs)))
            good_seconds = np.sum(valid_mask[start_idx:end_idx]) / fs

            breaths_in_window = breath_times[
                (breath_times >= clipped_start_sec) & (breath_times < clipped_end_sec)
            ]
            breath_count = len(breaths_in_window)
            bpm = breath_count / good_seconds * 60 if good_seconds >= MIN_GOOD_SECONDS_FOR_BPM else np.nan

        rows.append({
            "relative_minute": relative_minute,
            "window_center_relative_min": relative_minute + 0.5,
            "window_start_relative_min": relative_minute,
            "window_end_relative_min": relative_minute + 1,
            "start_sec_from_recording": start_sec,
            "end_sec_from_recording": end_sec,
            "good_seconds": good_seconds,
            "bad_seconds": max(0.0, 60.0 - good_seconds),
            "breath_count": breath_count,
            "bpm": bpm,
            "full_window_available": full_window_available,
        })

    return pd.DataFrame(rows)


def calculate_event_aligned_minute_integrated(
    integrated, artifact_mask, fs, total_duration_sec, event_sec,
    minutes_before=10, minutes_after=10
):
    """
    Per-minute MEAN integrated EMG (breathing depth), aligned the same way as
    calculate_event_aligned_bpm() above (same +/-N minute windows, same
    "needs >= MIN_GOOD_SECONDS_FOR_BPM clean seconds or the value is NaN" rule),
    but averaging the integrated-EMG envelope instead of counting breaths.
    Artifact (shock-excluded) samples are left out of the average.
    """
    rows = []

    for relative_minute in range(-minutes_before, minutes_after):
        start_sec = event_sec + relative_minute * 60
        end_sec = start_sec + 60

        full_window_available = start_sec >= 0 and end_sec <= total_duration_sec
        clipped_start_sec = max(0.0, start_sec)
        clipped_end_sec = min(float(total_duration_sec), end_sec)

        if clipped_end_sec <= clipped_start_sec:
            good_seconds = 0.0
            mean_integrated_uv = np.nan
        else:
            start_idx = max(0, int(np.floor(clipped_start_sec * fs)))
            end_idx = min(len(artifact_mask), int(np.ceil(clipped_end_sec * fs)))
            valid_slice = ~artifact_mask[start_idx:end_idx]
            good_seconds = np.sum(valid_slice) / fs

            if good_seconds >= MIN_GOOD_SECONDS_FOR_BPM:
                integrated_slice = integrated[start_idx:end_idx]
                mean_integrated_uv = np.mean(integrated_slice[valid_slice])
            else:
                mean_integrated_uv = np.nan

        rows.append({
            "relative_minute": relative_minute,
            "window_center_relative_min": relative_minute + 0.5,
            "window_start_relative_min": relative_minute,
            "window_end_relative_min": relative_minute + 1,
            "start_sec_from_recording": start_sec,
            "end_sec_from_recording": end_sec,
            "good_seconds": good_seconds,
            "bad_seconds": max(0.0, 60.0 - good_seconds),
            "mean_integrated_emg_uV": mean_integrated_uv,
            "full_window_available": full_window_available,
        })

    return pd.DataFrame(rows)


def extract_event_aligned_integrated_trace(
    t, integrated_display, artifact_mask, event_sec, segment_start_datetime,
    running_start_dt, running_end_dt,
    minutes_before=10, minutes_after=10, downsample_factor=1
):
    """
    Pull out the actual integrated-EMG envelope (not just detected peaks) for
    the +/-N minute window around an event, so it can be re-plotted or measured
    (e.g. breath-by-breath amplitude / depth) in another program.

    integrated_display already has NaN inside shock-excluded artifact segments
    (see compute_integrated_emg()), so those samples come through as NaN here
    too rather than a misleading interpolated value; is_artifact marks them
    explicitly as well for convenience.
    """
    requested_start_sec = event_sec - minutes_before * 60
    requested_end_sec = event_sec + minutes_after * 60
    window_start_sec = max(0.0, requested_start_sec)
    window_end_sec = min(float(t[-1]), requested_end_sec)

    window_mask = (t >= window_start_sec) & (t < window_end_sec)
    idx = np.where(window_mask)[0]

    if downsample_factor > 1:
        idx = idx[::downsample_factor]

    window_t = t[idx]
    relative_sec = window_t - event_sec
    real_time = segment_start_datetime + pd.to_timedelta(window_t, unit="s")

    if running_start_dt is not None and running_end_dt is not None:
        is_running = np.asarray((real_time >= running_start_dt) & (real_time < running_end_dt))
    else:
        is_running = np.zeros(len(idx), dtype=bool)

    trace_df = pd.DataFrame({
        "elapsed_sec_from_recording_start": window_t,
        "relative_sec_from_event": relative_sec,
        "relative_min_from_event": relative_sec / 60,
        "real_data_time": real_time,
        "integrated_emg_uV": integrated_display[idx],
        "is_artifact": artifact_mask[idx],
        "is_running": is_running,
    })
    return trace_df


def calculate_event_summary(aligned_df):
    pre = aligned_df[aligned_df["window_center_relative_min"] < 0]["bpm"].dropna()
    post = aligned_df[aligned_df["window_center_relative_min"] > 0]["bpm"].dropna()

    def mean_sem(values):
        if len(values) == 0:
            return np.nan, np.nan
        mean = values.mean()
        sem = values.sem() if len(values) > 1 else np.nan
        return mean, sem

    pre_mean, pre_sem = mean_sem(pre)
    post_mean, post_sem = mean_sem(post)

    return {
        "pre_mean": pre_mean, "pre_sem": pre_sem,
        "post_mean": post_mean, "post_sem": post_sem,
        "delta_bpm": post_mean - pre_mean if not (pd.isna(pre_mean) or pd.isna(post_mean)) else np.nan,
        "pre_n": len(pre), "post_n": len(post),
    }


# ============================================================
# Plots
# ============================================================

def make_event_aligned_bpm_plot(aligned_df, output_path, event_dt, event_label):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(aligned_df["window_center_relative_min"], aligned_df["bpm"], marker="o", linewidth=1.5)
    ax.axvline(0, linestyle="--", linewidth=1.2, label=event_label)
    ax.set_xlim(-10, 10)
    ax.set_xticks(np.arange(-10, 11, 1))
    ax.set_xlabel(f"Time relative to {event_label.lower()} (min)")
    ax.set_ylabel("Respiratory rate (BPM)")
    ax.set_title(f"BPM aligned to {event_label.lower()}\n{event_label} = {event_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def make_event_aligned_integrated_plot(aligned_df, output_path, event_dt, event_label):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        aligned_df["window_center_relative_min"], aligned_df["mean_integrated_emg_uV"],
        marker="o", linewidth=1.5, color="darkgreen"
    )
    ax.axvline(0, linestyle="--", linewidth=1.2, label=event_label)
    ax.set_xlim(-10, 10)
    ax.set_xticks(np.arange(-10, 11, 1))
    ax.set_xlabel(f"Time relative to {event_label.lower()} (min)")
    ax.set_ylabel("Mean integrated diaphragm EMG (\u00b5V)")
    ax.set_title(
        f"Breathing depth (mean integrated EMG) aligned to {event_label.lower()}\n"
        f"{event_label} = {event_dt.strftime('%Y-%m-%d %H:%M:%S')}"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def make_start_stop_comparison_plot(start_df, stop_df, output_png, output_pdf, running_start_dt, running_stop_dt):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    panels = [
        (axes[0], start_df, "Running Start", running_start_dt),
        (axes[1], stop_df, "Running Stop", running_stop_dt),
    ]

    all_bpm = pd.concat([start_df["bpm"], stop_df["bpm"]]).dropna()
    if len(all_bpm) > 0:
        span = all_bpm.max() - all_bpm.min() if all_bpm.max() > all_bpm.min() else all_bpm.max()
        padding = max(10.0, 0.05 * span)
        y_limits = (all_bpm.min() - padding, all_bpm.max() + padding)
    else:
        y_limits = None

    for ax, df_i, label, event_dt in panels:
        ax.plot(df_i["window_center_relative_min"], df_i["bpm"], marker="o", linewidth=1.5)
        ax.axvline(0, linestyle="--", linewidth=1.2, label=label)
        ax.set_xlim(-10, 10)
        ax.set_xticks(np.arange(-10, 11, 2))
        if y_limits is not None:
            ax.set_ylim(*y_limits)
        ax.set_xlabel(f"Time relative to {label.lower()} (min)")
        ax.set_title(f"{label}\n{event_dt.strftime('%Y-%m-%d %H:%M:%S')}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    axes[0].set_ylabel("Respiratory rate (BPM)")
    fig.suptitle("Running Start vs Running Stop — Respiratory Rate", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_pdf)
    plt.close(fig)


def format_relative_time(seconds):
    sign = "+" if seconds > 0 else "-" if seconds < 0 else ""
    seconds = abs(int(round(seconds)))
    minutes, sec = divmod(seconds, 60)
    return f"{sign}{minutes:02d}:{sec:02d}"


def shade_artifact_segments(ax, x_values, page_mask, artifact_mask_chunk):
    page_x = x_values[page_mask]
    page_bad = artifact_mask_chunk[page_mask]
    if len(page_x) == 0:
        return

    in_bad = False
    start_bad = None
    for i in range(len(page_x)):
        if page_bad[i] and not in_bad:
            start_bad = page_x[i]
            in_bad = True
        if in_bad and ((not page_bad[i]) or i == len(page_x) - 1):
            end_bad = page_x[i]
            ax.axvspan(start_bad, end_bad, color="#a9d3f5", alpha=0.6, zorder=0)
            in_bad = False


def make_event_aligned_pdf(
    output_pdf, t, emg_filtered, artifact_mask, integrated, integrated_display,
    breath_peaks, temp_times, temp_vals,
    event_dt, event_sec, event_label, aligned_bpm_df,
    running_start_dt, running_end_dt, segment_start_datetime,
    artifact_threshold_uv, peak_prominence_uv, noise_floor_uv,
    minutes_before=10, minutes_after=10
):
    """Create one QC PDF around a specified event (running start or stop)."""
    requested_start_sec = event_sec - minutes_before * 60
    requested_end_sec = event_sec + minutes_after * 60
    window_start_sec = max(0.0, requested_start_sec)
    window_end_sec = min(float(t[-1]), requested_end_sec)

    if window_end_sec <= window_start_sec:
        raise ValueError(f"The {event_label}-aligned PDF window is outside the recording.")

    window_mask = (t >= window_start_sec) & (t < window_end_sec)
    global_indices = np.where(window_mask)[0]
    if len(global_indices) < 2:
        raise ValueError(f"Not enough EMG samples in the {event_label}-aligned window.")

    start_idx = global_indices[0]
    end_idx = global_indices[-1] + 1
    window_t = t[start_idx:end_idx]
    relative_sec = window_t - event_sec
    window_emg = emg_filtered[start_idx:end_idx]
    window_mask_art = artifact_mask[start_idx:end_idx]
    window_integrated = integrated[start_idx:end_idx]
    window_integrated_display = integrated_display[start_idx:end_idx]

    peak_mask = (breath_peaks >= start_idx) & (breath_peaks < end_idx)
    window_peaks = breath_peaks[peak_mask] - start_idx

    available_start_rel = relative_sec[0]
    available_end_rel = relative_sec[-1]
    summary = calculate_event_summary(aligned_bpm_df)

    with PdfPages(output_pdf) as pdf:
        # ---- Page 1: text summary ----
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle(f"{event_label}-Aligned Diaphragm EMG QC Report", fontsize=16)

        text_lines = [
            f"{event_label} (time zero): {event_dt.strftime('%Y-%m-%d %H:%M:%S')}",
            f"Requested PDF window: -{minutes_before} to +{minutes_after} min",
            f"Available EMG window: {format_relative_time(available_start_rel)} to {format_relative_time(available_end_rel)}",
            f"High-pass filter: {HIGHPASS_HZ} Hz, order {FILTER_ORDER}",
            f"Estimated noise floor for this recording: {noise_floor_uv:.5f} uV",
            f"Artifact threshold: |EMG| > {artifact_threshold_uv:.4f} uV ({ARTIFACT_SD_MULTIPLIER} x noise floor), pre-pad {PRE_PAD_MS} ms, post-pad {POST_PAD_MS} ms",
            f"Integration window: {INTEGRATION_WINDOW_MS} ms moving average of rectified EMG",
            f"Breath detection: prominence > {peak_prominence_uv:.5f} uV ({PEAK_PROMINENCE_SD_MULTIPLIER} x noise floor), min spacing {MIN_BREATH_DISTANCE_SEC*1000:.0f} ms",
            f"Detected breaths in displayed window: {len(window_peaks)}",
            "",
            f"Pre-event BPM (-10 to 0 min): {summary['pre_mean']:.1f} +/- {summary['pre_sem']:.1f} (n={summary['pre_n']})",
            f"Post-event BPM (0 to +10 min): {summary['post_mean']:.1f} +/- {summary['post_sem']:.1f} (n={summary['post_n']})",
            f"Delta BPM (post - pre): {summary['delta_bpm']:.1f}",
            "",
            "Window center    BPM       Good sec    Breaths    Full minute",
            "-" * 72,
        ]

        for _, row in aligned_bpm_df.iterrows():
            bpm_text = "NaN" if pd.isna(row["bpm"]) else f"{row['bpm']:.1f}"
            text_lines.append(
                f"{row['window_center_relative_min']:>+8.1f}"
                f"{bpm_text:>10}"
                f"{row['good_seconds']:>12.1f}"
                f"{int(row['breath_count']):>11d}"
                f"{str(bool(row['full_window_available'])):>15}"
            )

        fig.text(0.06, 0.92, "\n".join(text_lines), va="top", ha="left", fontsize=9, family="monospace")
        plt.axis("off")
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 2: BPM curve ----
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.plot(aligned_bpm_df["window_center_relative_min"], aligned_bpm_df["bpm"], marker="o", linewidth=1.5)
        ax.axvline(0, linestyle="--", linewidth=1.2, label=event_label)
        ax.set_xlim(-minutes_before, minutes_after)
        ax.set_xticks(np.arange(-minutes_before, minutes_after + 1, 1))
        ax.set_xlabel(f"Time relative to {event_label.lower()} (min)")
        ax.set_ylabel("Respiratory rate (BPM)")
        ax.set_title(f"1-min BPM plotted at window centers; {event_label.lower()} = 0 min")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 3: temperature, real samples only, no interpolation ----
        temp_window_mask = (temp_times >= window_start_sec) & (temp_times < window_end_sec)
        temp_rel = temp_times[temp_window_mask] - event_sec
        temp_win_vals = temp_vals[temp_window_mask]

        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(temp_rel, temp_win_vals, "o-", color="crimson", ms=3, linewidth=0.8)
        ax.axvline(0, linestyle="--", linewidth=1.2, color="black", label=event_label)
        ax.set_xlim(-minutes_before * 60, minutes_after * 60)
        ax.set_xlabel(f"Time relative to {event_label.lower()} (s)")
        ax.set_ylabel("Temperature (deg C)")
        ax.set_title(f"Body temperature — real samples only, no interpolation\n{event_label} = {event_dt.strftime('%Y-%m-%d %H:%M:%S')}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Strip-chart pages: ROW_SECONDS per row, ROWS_PER_PAGE rows per page ----
        row_len = ROW_SECONDS * FS
        n_total = len(window_emg)
        n_rows = int(np.ceil(n_total / row_len))

        clean_vals = window_emg[~window_mask_art]
        emg_ylim = np.nanpercentile(np.abs(clean_vals), 99.5) * 1.4 if len(clean_vals) else 1.0

        peak_set = np.zeros(n_total, dtype=bool)
        peak_set[window_peaks] = True

        for page_start in range(0, n_rows, ROWS_PER_PAGE):
            page_rows = list(range(page_start, min(page_start + ROWS_PER_PAGE, n_rows)))
            n_blocks = len(page_rows)
            fig = plt.figure(figsize=(14, 2.6 * n_blocks))
            outer = gridspec.GridSpec(n_blocks, 1, figure=fig, hspace=0.75)

            for bidx, r in enumerate(page_rows):
                inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[bidx], hspace=0.08, height_ratios=[1, 1])
                ax_e = fig.add_subplot(inner[0])
                ax_i = fig.add_subplot(inner[1], sharex=ax_e)

                s0 = r * row_len
                s1 = min(s0 + row_len, n_total)
                tt = relative_sec[s0:s1]
                ee = window_emg[s0:s1]
                ii = window_integrated_display[s0:s1]
                mm = window_mask_art[s0:s1]
                pk_local = np.where(peak_set[s0:s1])[0]

                abs_t = window_t[s0:s1]
                real_time = segment_start_datetime + pd.to_timedelta(abs_t, unit="s")
                if running_start_dt is not None and running_end_dt is not None:
                    running_mask = (real_time >= running_start_dt) & (real_time < running_end_dt)
                else:
                    running_mask = np.zeros(len(tt), dtype=bool)

                shade_artifact_segments(ax_e, tt, np.ones(len(tt), dtype=bool), mm)
                ax_e.plot(tt, np.where(running_mask, np.nan, ee), color=NOT_RUNNING_COLOR, lw=0.4)
                ax_e.plot(tt, np.where(running_mask, ee, np.nan), color=RUNNING_COLOR, lw=0.4)
                ax_e.set_ylim(-emg_ylim, emg_ylim)
                ax_e.set_xlim(tt[0], tt[0] + ROW_SECONDS)
                rel_min = tt[0] / 60
                ax_e.set_ylabel("EMG (\u00b5V)", fontsize=7)
                ax_e.set_title(
                    f"{rel_min:+.2f} min from {event_label.lower()}   (t={tt[0]:.0f}-{tt[0]+ROW_SECONDS:.0f}s)",
                    fontsize=8, loc="left", pad=4
                )
                ax_e.tick_params(labelsize=6, labelbottom=False)

                shade_artifact_segments(ax_i, tt, np.ones(len(tt), dtype=bool), mm)
                ax_i.plot(tt, np.where(running_mask, np.nan, ii), color=NOT_RUNNING_COLOR_INTEGRATED, lw=0.6)
                ax_i.plot(tt, np.where(running_mask, ii, np.nan), color=RUNNING_COLOR_INTEGRATED, lw=0.6)
                if len(pk_local):
                    ax_i.plot(tt[pk_local], window_integrated[s0:s1][pk_local], "rx", ms=5, zorder=3)

                row_clean = ii[~mm[:len(ii)]] if len(mm) >= len(ii) else ii
                row_clean = row_clean[~np.isnan(row_clean)]
                row_ylim = np.nanmax(row_clean) * 1.25 if len(row_clean) and np.nanmax(row_clean) > 0 else 0.02
                ax_i.set_ylim(0, row_ylim)
                ax_i.set_xlim(tt[0], tt[0] + ROW_SECONDS)
                ax_i.set_ylabel("Int.EMG (\u00b5V)", fontsize=7)
                ax_i.tick_params(labelsize=6)
                ax_i.set_xlabel("Time (s)", fontsize=7)

            legend_elems = [
                Line2D([0], [0], color=RUNNING_COLOR, lw=1.5, label="running"),
                Line2D([0], [0], color=NOT_RUNNING_COLOR, lw=1.5, label="not running"),
                Line2D([0], [0], color="#a9d3f5", lw=6, alpha=0.6, label="excluded (shock artifact)"),
            ]
            fig.legend(handles=legend_elems, loc="upper right", fontsize=7, ncol=3,
                       bbox_to_anchor=(0.98, 0.995), frameon=False)

            fig.subplots_adjust(left=0.06, right=0.98, top=0.94, bottom=0.04)
            pdf.savefig(fig)
            plt.close(fig)


def highlight_running_rows_in_excel(excel_path, running_column_name="is_running"):
    from openpyxl import load_workbook

    wb = load_workbook(excel_path)
    ws = wb.active

    header = [cell.value for cell in ws[1]]
    if running_column_name not in header:
        wb.save(excel_path)
        return

    running_col_idx = header.index(running_column_name) + 1
    fill = PatternFill(start_color="D9D2E9", end_color="D9D2E9", fill_type="solid")

    for row_idx in range(2, ws.max_row + 1):
        if ws.cell(row=row_idx, column=running_col_idx).value is True:
            for col_idx in range(1, ws.max_column + 1):
                ws.cell(row=row_idx, column=col_idx).fill = fill

    wb.save(excel_path)


# ============================================================
# Select file
# ============================================================

step("STEP 8: opening the file-selection popup")
file_path = select_input_file()

if not file_path:
    step("No file was selected. The program will stop now.")
    raise SystemExit("File selection cancelled.")

file_path = os.path.abspath(os.path.expanduser(file_path.strip()))
step(f"Selected input path: {file_path}")
step(f"File exists: {os.path.isfile(file_path)}")

if not os.path.isfile(file_path):
    raise FileNotFoundError(
        f"The selected file does not exist:\n{file_path}\n\n"
        "If it is stored in OneDrive, make sure it is downloaded locally."
    )

file_size_gb = os.path.getsize(file_path) / (1024 ** 3)
step(f"Input file size: {file_size_gb:.3f} GB")
step("STEP 9: input file selection and validation completed")


# ============================================================
# Print first 20 lines
# ============================================================

step("STEP 10: reading the first 20 lines")
print("\n" + "=" * 80)
print("FIRST 20 LINES OF FILE")
print("=" * 80)

with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
    for i in range(20):
        line = f.readline()
        if not line:
            break
        print(f"{i + 1:02d}: {line.rstrip()}")

print("=" * 80)
step("STEP 11: first 20 lines printed")


# ============================================================
# Read data
# ============================================================

step("STEP 12: searching for the data header line")
data_start_line, header_lines = find_data_start_line(file_path)
step(f"Data header found at zero-based line index: {data_start_line}")

step("STEP 13: starting pandas read_csv; a large ASCII file may take several minutes")
read_start = time.time()
df = pd.read_csv(file_path, skiprows=data_start_line, low_memory=False)
step(f"STEP 14: read_csv completed in {(time.time() - read_start) / 60:.2f} min; rows loaded: {len(df):,}")

df.columns = df.columns.str.strip()
print("\nColumns:")
print(df.columns)

time_raw = df.iloc[:, 0].astype(str).str.strip()
emg_raw_full = pd.to_numeric(df.iloc[:, EMG_COLUMN_INDEX], errors="coerce").to_numpy()
# The DSI ASCII export stores this channel in mV; convert to microvolts (uV) here
# so every downstream amplitude (filtered EMG, integrated EMG, noise floor,
# artifact threshold, peak prominence) is reported in uV instead of mV.
emg_raw_full = emg_raw_full * 1000.0
temp_raw_full = pd.to_numeric(df.iloc[:, TEMP_COLUMN_INDEX], errors="coerce").to_numpy()

time_datetime = pd.to_datetime(time_raw, format="%m/%d/%Y %I:%M:%S.%f %p", errors="coerce")

first_valid_index = time_datetime.first_valid_index()
if first_valid_index is None:
    raise ValueError("Could not parse time column.")

first_time = time_datetime.iloc[first_valid_index]
time_sec_full = (time_datetime - first_time).dt.total_seconds().to_numpy()

valid = ~np.isnan(time_sec_full) & ~np.isnan(emg_raw_full)
time_sec = time_sec_full[valid]
emg_raw = emg_raw_full[valid]
temp_raw = temp_raw_full[valid]

print("\nData summary:")
print(f"Valid data points: {len(emg_raw)}")
print(f"Total duration: {time_sec[-1] / 60:.2f} min")
print(f"Raw EMG range: {np.nanmin(emg_raw):.4f} to {np.nanmax(emg_raw):.4f} uV")
step("STEP 15: timestamps, EMG column, and temperature column parsed")

t = time_sec - time_sec[0]
segment_start_datetime = first_time + pd.to_timedelta(time_sec[0], unit="s")


# ============================================================
# Filter EMG (300 Hz high-pass)
# ============================================================

step("STEP 16: starting 300 Hz high-pass filtering")
filter_start = time.time()
emg_filtered = highpass_filter(emg_raw, FS, HIGHPASS_HZ, FILTER_ORDER)
step(f"STEP 17: filtering completed in {time.time() - filter_start:.1f} s")


# ============================================================
# Shock-artifact mask
# ============================================================

step("STEP 18: estimating this recording's noise floor")
noise_floor_uv = estimate_noise_floor(emg_filtered)
artifact_threshold_uv = ARTIFACT_SD_MULTIPLIER * noise_floor_uv
peak_prominence_uv = PEAK_PROMINENCE_SD_MULTIPLIER * noise_floor_uv
print(f"\nAdaptive thresholds for this recording:")
print(f"Estimated noise floor (robust SD): {noise_floor_uv:.5f} uV")
print(f"Artifact threshold ({ARTIFACT_SD_MULTIPLIER} x noise floor): {artifact_threshold_uv:.4f} uV")
print(f"Peak prominence ({PEAK_PROMINENCE_SD_MULTIPLIER} x noise floor): {peak_prominence_uv:.5f} uV")

step("STEP 19: starting shock-artifact mask calculation")
artifact_mask, raw_over_threshold = make_artifact_mask(
    emg_filtered, FS, artifact_threshold_uv, PRE_PAD_MS, POST_PAD_MS
)
valid_mask = ~artifact_mask

print("\nArtifact detection:")
print(f"Samples over {artifact_threshold_uv:.4f} uV threshold: {np.sum(raw_over_threshold)}")
print(f"Samples excluded after padding: {np.sum(artifact_mask)} ({100*np.mean(artifact_mask):.2f}%)")
step("STEP 20: artifact mask completed")


# ============================================================
# Integrated EMG and breath detection
# ============================================================

step("STEP 21: computing integrated EMG (rectify + moving-average envelope)")
integrated, integrated_display = compute_integrated_emg(emg_filtered, artifact_mask, FS, INTEGRATION_WINDOW_MS)

step("STEP 22: detecting breaths on the integrated EMG")
breath_peaks = detect_breaths(integrated, artifact_mask, FS, peak_prominence_uv, MIN_BREATH_DISTANCE_SEC)
breath_times = t[breath_peaks]
print(f"Total breaths detected: {len(breath_peaks)}")
step("STEP 22b: breath detection completed")


# ============================================================
# Temperature: real samples only
# ============================================================

step("STEP 23: extracting real (non-interpolated) temperature samples")
temp_times, temp_vals = extract_real_temperature_samples(temp_raw, t)
print(f"Real temperature samples: {len(temp_times)}")
step("STEP 24: temperature extraction completed")


# ============================================================
# Per-minute BPM over the whole recording
# ============================================================

step("STEP 25: calculating full-recording minute BPM")
minute_bpm_df = calculate_minute_bpm(breath_times, valid_mask, FS, t[-1], segment_start_datetime)

step("STEP 25b: running automatic parameter self-check")
self_check_warnings = run_parameter_self_check(integrated, breath_peaks, minute_bpm_df, segment_start_datetime, FS)

step("STEP 26: calculating running start and running stop times")
running_start_dt, running_end_dt = get_running_interval(segment_start_datetime)
minute_bpm_df = add_running_flag(minute_bpm_df, running_start_dt, running_end_dt)

running_start_bpm_df = None
running_stop_bpm_df = None
running_start_integrated_df = None
running_stop_integrated_df = None

if running_start_dt is not None and running_end_dt is not None:
    print(f"\nRunning period marked: {running_start_dt} to {running_end_dt}")
    print(f"Running duration: {parse_duration_to_seconds(RUNNING_DURATION) / 60:.3f} min")

    running_start_sec = (running_start_dt - segment_start_datetime).total_seconds()
    running_end_sec = (running_end_dt - segment_start_datetime).total_seconds()

    step("STEP 27: calculating BPM aligned to running start from -10 to +10 min")
    running_start_bpm_df = calculate_event_aligned_bpm(
        breath_times, valid_mask, FS, t[-1], running_start_sec, minutes_before=10, minutes_after=10
    )

    step("STEP 27b: calculating per-minute mean integrated EMG aligned to running start")
    running_start_integrated_df = calculate_event_aligned_minute_integrated(
        integrated, artifact_mask, FS, t[-1], running_start_sec, minutes_before=10, minutes_after=10
    )

    step("STEP 28: calculating BPM aligned to running stop from -10 to +10 min")
    running_stop_bpm_df = calculate_event_aligned_bpm(
        breath_times, valid_mask, FS, t[-1], running_end_sec, minutes_before=10, minutes_after=10
    )

    step("STEP 28b: calculating per-minute mean integrated EMG aligned to running stop")
    running_stop_integrated_df = calculate_event_aligned_minute_integrated(
        integrated, artifact_mask, FS, t[-1], running_end_sec, minutes_before=10, minutes_after=10
    )

    for df_i, event_dt in [
        (running_start_bpm_df, running_start_dt), (running_stop_bpm_df, running_end_dt),
        (running_start_integrated_df, running_start_dt), (running_stop_integrated_df, running_end_dt),
    ]:
        df_i["window_start_real_time"] = event_dt + pd.to_timedelta(df_i["window_start_relative_min"], unit="min")
        df_i["window_end_real_time"] = event_dt + pd.to_timedelta(df_i["window_end_relative_min"], unit="min")

    step("STEP 29: BPM and integrated-EMG aligned calculations completed")
else:
    print("\nNo running period marked.")

mean_minute_bpm = minute_bpm_df["bpm"].mean(skipna=True)
median_minute_bpm = minute_bpm_df["bpm"].median(skipna=True)

print("\nBreath detection summary:")
print(f"Detected breaths: {len(breath_peaks)}")
print(f"Mean of full-recording 1-min BPM values: {mean_minute_bpm:.1f}")
print(f"Median of full-recording 1-min BPM values: {median_minute_bpm:.1f}")


# ============================================================
# Output folders
# ============================================================

input_folder = os.path.dirname(file_path)
base_name = os.path.splitext(os.path.basename(file_path))[0]
output_folder = os.path.join(input_folder, f"{base_name}_RunningStart_RunningStop_Aligned_Output")
start_folder = os.path.join(output_folder, "RunningStart")
stop_folder = os.path.join(output_folder, "RunningStop")

step("STEP 30: creating output folders")
os.makedirs(start_folder, exist_ok=True)
os.makedirs(stop_folder, exist_ok=True)
step(f"Output folder: {output_folder}")

step("STEP 30b: writing parameter self-check report")
qc_warnings_path = os.path.join(output_folder, f"{base_name}_PARAMETER_SELF_CHECK.txt")
with open(qc_warnings_path, "w") as f:
    f.write(f"Parameter self-check for: {base_name}\n")
    f.write(f"ARTIFACT_SD_MULTIPLIER = {ARTIFACT_SD_MULTIPLIER}\n")
    f.write(f"PEAK_PROMINENCE_SD_MULTIPLIER = {PEAK_PROMINENCE_SD_MULTIPLIER}\n")
    f.write(f"Estimated noise floor: {noise_floor_uv:.5f} uV\n")
    f.write(f"Derived artifact threshold: {artifact_threshold_uv:.4f} uV\n")
    f.write(f"Derived peak prominence: {peak_prominence_uv:.5f} uV\n\n")
    if self_check_warnings:
        f.write("WARNINGS (this file's detection may need different multipliers):\n")
        for w in self_check_warnings:
            f.write(f"- {w}\n\n")
    else:
        f.write("No warnings - detection looks consistent for this recording.\n")
outlier_breaths, _ = find_outlier_breaths(integrated, breath_peaks)
if len(outlier_breaths) > 0:
    outlier_csv = os.path.join(output_folder, f"{base_name}_outlier_breath_times.csv")
    outlier_df = pd.DataFrame({
        "elapsed_sec": t[outlier_breaths],
        "real_data_time": segment_start_datetime + pd.to_timedelta(t[outlier_breaths], unit="s"),
        "integrated_height_uV": integrated[outlier_breaths],
    })
    outlier_df.to_csv(outlier_csv, index=False)
    print(f"Outlier breath times written to: {outlier_csv}")

aligned_export_columns = [
    "relative_minute", "window_center_relative_min", "window_start_relative_min",
    "window_end_relative_min", "window_start_real_time", "window_end_real_time",
    "bpm", "good_seconds", "bad_seconds", "breath_count", "full_window_available",
]

integrated_export_columns = [
    "relative_minute", "window_center_relative_min", "window_start_relative_min",
    "window_end_relative_min", "window_start_real_time", "window_end_real_time",
    "mean_integrated_emg_uV", "good_seconds", "bad_seconds", "full_window_available",
]

if running_start_bpm_df is not None and running_stop_bpm_df is not None:
    # ---- Running Start outputs ----
    start_csv = os.path.join(start_folder, f"{base_name}_RunningStart_BPM_-10_to_+10min.csv")
    start_excel = os.path.join(start_folder, f"{base_name}_RunningStart_BPM_-10_to_+10min.xlsx")
    start_png = os.path.join(start_folder, f"{base_name}_RunningStart_BPM_-10_to_+10min.png")
    start_pdf = os.path.join(start_folder, f"{base_name}_RunningStart_QC_-10_to_+10min.pdf")

    step("STEP 31: exporting Running Start CSV, Excel, PNG, and QC PDF")
    running_start_bpm_df[aligned_export_columns].to_csv(start_csv, index=False)
    running_start_bpm_df[aligned_export_columns].to_excel(start_excel, index=False)
    make_event_aligned_bpm_plot(running_start_bpm_df, start_png, running_start_dt, "Running Start")
    make_event_aligned_pdf(
        output_pdf=start_pdf, t=t, emg_filtered=emg_filtered, artifact_mask=artifact_mask,
        integrated=integrated, integrated_display=integrated_display, breath_peaks=breath_peaks,
        temp_times=temp_times, temp_vals=temp_vals,
        event_dt=running_start_dt, event_sec=running_start_sec, event_label="Running Start",
        aligned_bpm_df=running_start_bpm_df,
        running_start_dt=running_start_dt, running_end_dt=running_end_dt,
        segment_start_datetime=segment_start_datetime,
        artifact_threshold_uv=artifact_threshold_uv, peak_prominence_uv=peak_prominence_uv,
        noise_floor_uv=noise_floor_uv,
        minutes_before=10, minutes_after=10,
    )

    # ---- Running Start: per-minute mean integrated EMG (breathing depth) ----
    start_integrated_csv = os.path.join(start_folder, f"{base_name}_RunningStart_IntegratedEMG_PerMinuteMean_-10_to_+10min.csv")
    start_integrated_excel = os.path.join(start_folder, f"{base_name}_RunningStart_IntegratedEMG_PerMinuteMean_-10_to_+10min.xlsx")
    start_integrated_png = os.path.join(start_folder, f"{base_name}_RunningStart_IntegratedEMG_PerMinuteMean_-10_to_+10min.png")

    step("STEP 31b: exporting Running Start per-minute mean integrated EMG")
    running_start_integrated_df[integrated_export_columns].to_csv(start_integrated_csv, index=False)
    running_start_integrated_df[integrated_export_columns].to_excel(start_integrated_excel, index=False)
    make_event_aligned_integrated_plot(running_start_integrated_df, start_integrated_png, running_start_dt, "Running Start")

    # ---- Running Start: full-resolution integrated EMG trace (for plotting elsewhere) ----
    start_trace_csv = os.path.join(start_folder, f"{base_name}_RunningStart_IntegratedEMG_Trace_-10_to_+10min.csv")
    step("STEP 31c: exporting Running Start full-resolution integrated EMG trace")
    running_start_trace_df = extract_event_aligned_integrated_trace(
        t=t, integrated_display=integrated_display, artifact_mask=artifact_mask,
        event_sec=running_start_sec, segment_start_datetime=segment_start_datetime,
        running_start_dt=running_start_dt, running_end_dt=running_end_dt,
        minutes_before=10, minutes_after=10, downsample_factor=TRACE_EXPORT_DOWNSAMPLE_FACTOR,
    )
    running_start_trace_df.to_csv(start_trace_csv, index=False)
    step(f"STEP 31c: Running Start trace exported ({len(running_start_trace_df):,} rows)")
    del running_start_trace_df  # free memory before building the Running Stop trace

    # ---- Running Stop outputs ----
    stop_csv = os.path.join(stop_folder, f"{base_name}_RunningStop_BPM_-10_to_+10min.csv")
    stop_excel = os.path.join(stop_folder, f"{base_name}_RunningStop_BPM_-10_to_+10min.xlsx")
    stop_png = os.path.join(stop_folder, f"{base_name}_RunningStop_BPM_-10_to_+10min.png")
    stop_pdf = os.path.join(stop_folder, f"{base_name}_RunningStop_QC_-10_to_+10min.pdf")

    step("STEP 32: exporting Running Stop CSV, Excel, PNG, and QC PDF")
    running_stop_bpm_df[aligned_export_columns].to_csv(stop_csv, index=False)
    running_stop_bpm_df[aligned_export_columns].to_excel(stop_excel, index=False)
    make_event_aligned_bpm_plot(running_stop_bpm_df, stop_png, running_end_dt, "Running Stop")
    make_event_aligned_pdf(
        output_pdf=stop_pdf, t=t, emg_filtered=emg_filtered, artifact_mask=artifact_mask,
        integrated=integrated, integrated_display=integrated_display, breath_peaks=breath_peaks,
        temp_times=temp_times, temp_vals=temp_vals,
        event_dt=running_end_dt, event_sec=running_end_sec, event_label="Running Stop",
        aligned_bpm_df=running_stop_bpm_df,
        running_start_dt=running_start_dt, running_end_dt=running_end_dt,
        segment_start_datetime=segment_start_datetime,
        artifact_threshold_uv=artifact_threshold_uv, peak_prominence_uv=peak_prominence_uv,
        noise_floor_uv=noise_floor_uv,
        minutes_before=10, minutes_after=10,
    )

    # ---- Running Stop: per-minute mean integrated EMG (breathing depth) ----
    stop_integrated_csv = os.path.join(stop_folder, f"{base_name}_RunningStop_IntegratedEMG_PerMinuteMean_-10_to_+10min.csv")
    stop_integrated_excel = os.path.join(stop_folder, f"{base_name}_RunningStop_IntegratedEMG_PerMinuteMean_-10_to_+10min.xlsx")
    stop_integrated_png = os.path.join(stop_folder, f"{base_name}_RunningStop_IntegratedEMG_PerMinuteMean_-10_to_+10min.png")

    step("STEP 32b: exporting Running Stop per-minute mean integrated EMG")
    running_stop_integrated_df[integrated_export_columns].to_csv(stop_integrated_csv, index=False)
    running_stop_integrated_df[integrated_export_columns].to_excel(stop_integrated_excel, index=False)
    make_event_aligned_integrated_plot(running_stop_integrated_df, stop_integrated_png, running_end_dt, "Running Stop")

    # ---- Running Stop: full-resolution integrated EMG trace (for plotting elsewhere) ----
    stop_trace_csv = os.path.join(stop_folder, f"{base_name}_RunningStop_IntegratedEMG_Trace_-10_to_+10min.csv")
    step("STEP 32c: exporting Running Stop full-resolution integrated EMG trace")
    running_stop_trace_df = extract_event_aligned_integrated_trace(
        t=t, integrated_display=integrated_display, artifact_mask=artifact_mask,
        event_sec=running_end_sec, segment_start_datetime=segment_start_datetime,
        running_start_dt=running_start_dt, running_end_dt=running_end_dt,
        minutes_before=10, minutes_after=10, downsample_factor=TRACE_EXPORT_DOWNSAMPLE_FACTOR,
    )
    running_stop_trace_df.to_csv(stop_trace_csv, index=False)
    step(f"STEP 32c: Running Stop trace exported ({len(running_stop_trace_df):,} rows)")
    del running_stop_trace_df

    # ---- Side-by-side comparison ----
    comparison_png = os.path.join(output_folder, f"{base_name}_BPM_Start_vs_Stop.png")
    comparison_pdf = os.path.join(output_folder, f"{base_name}_BPM_Start_vs_Stop.pdf")
    step("STEP 33: creating side-by-side Running Start vs Running Stop figure")
    make_start_stop_comparison_plot(
        start_df=running_start_bpm_df, stop_df=running_stop_bpm_df,
        output_png=comparison_png, output_pdf=comparison_pdf,
        running_start_dt=running_start_dt, running_stop_dt=running_end_dt,
    )

    # ---- Summary statistics table ----
    start_summary = calculate_event_summary(running_start_bpm_df)
    stop_summary = calculate_event_summary(running_stop_bpm_df)
    summary_df = pd.DataFrame([
        {
            "event": "Running Start", "pre_mean_bpm": start_summary["pre_mean"],
            "pre_sem_bpm": start_summary["pre_sem"], "post_mean_bpm": start_summary["post_mean"],
            "post_sem_bpm": start_summary["post_sem"], "delta_bpm": start_summary["delta_bpm"],
            "pre_n": start_summary["pre_n"], "post_n": start_summary["post_n"],
        },
        {
            "event": "Running Stop", "pre_mean_bpm": stop_summary["pre_mean"],
            "pre_sem_bpm": stop_summary["pre_sem"], "post_mean_bpm": stop_summary["post_mean"],
            "post_sem_bpm": stop_summary["post_sem"], "delta_bpm": stop_summary["delta_bpm"],
            "pre_n": stop_summary["pre_n"], "post_n": stop_summary["post_n"],
        },
    ])
    summary_csv = os.path.join(output_folder, f"{base_name}_Start_Stop_BPM_summary.csv")
    summary_excel = os.path.join(output_folder, f"{base_name}_Start_Stop_BPM_summary.xlsx")
    summary_df.to_csv(summary_csv, index=False)
    summary_df.to_excel(summary_excel, index=False)

    # ---- Full-recording minute BPM export, with running rows highlighted ----
    full_minute_excel = os.path.join(output_folder, f"{base_name}_FullRecording_MinuteBPM.xlsx")
    minute_bpm_df.to_excel(full_minute_excel, index=False)
    highlight_running_rows_in_excel(full_minute_excel, "is_running")

    # ---- Temperature export (real samples, no interpolation) ----
    temp_df = pd.DataFrame({
        "elapsed_sec": temp_times,
        "real_data_time": segment_start_datetime + pd.to_timedelta(temp_times, unit="s"),
        "temperature_C": temp_vals,
    })
    temp_csv = os.path.join(output_folder, f"{base_name}_Temperature_RealSamples.csv")
    temp_df.to_csv(temp_csv, index=False)

    step("STEP 34: all Running Start and Running Stop outputs completed")
    print("\nCreated files:")
    print(f"Running Start folder (BPM, integrated-EMG per-minute mean, integrated-EMG full trace, QC PDF):\n{start_folder}")
    print(f"Running Stop folder (BPM, integrated-EMG per-minute mean, integrated-EMG full trace, QC PDF):\n{stop_folder}")
    print(f"Comparison PNG:\n{comparison_png}")
    print(f"Comparison PDF:\n{comparison_pdf}")
    print(f"Summary Excel:\n{summary_excel}")
    print(f"Full-recording minute BPM Excel:\n{full_minute_excel}")
    print(f"Temperature CSV:\n{temp_csv}")
    if TRACE_EXPORT_DOWNSAMPLE_FACTOR == 1:
        print(
            "\nNote: the '*_IntegratedEMG_Trace_-10_to_+10min.csv' files are full 1000 Hz "
            "resolution (~1.2 million rows each). If they are too large for your plotting "
            "software, set TRACE_EXPORT_DOWNSAMPLE_FACTOR (near the top of this script) to e.g. "
            "5 or 10 and re-run."
        )
else:
    print("\nAligned outputs were not created because running start/duration was not defined.")

step("STEP 35: ALL ANALYSIS COMPLETED SUCCESSFULLY")
print("\nDone.", flush=True)
print(f"All output files saved to:\n{output_folder}", flush=True)
