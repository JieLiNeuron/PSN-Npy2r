print("STEP 0: Python script started", flush=True)

import os
import re
import time
import traceback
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
print("STEP 5: imported Matplotlib", flush=True)

from scipy.signal import butter, filtfilt, find_peaks
from scipy.ndimage import binary_dilation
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

# Paste the complete path of the DSI ASCII file here.
# Example:
# FILE_PATH = r"/Users/lij9/Desktop/experiment/data.ascii"
FILE_PATH = r"/Users/lij9/Desktop/260706_#8409_C_Run_2026-07-06_17-50-40.ascii"

FS = 1000

# Process the full recording instead of only the full recording
PROCESS_FULL_FILE = True
CHUNK_SECONDS = 600
PAGE_SECONDS = 30

# Running time window in the original data clock time.
# Edit these two lines before running the script.
# RUNNING_START_TIME uses HH:MM format, for example "16:07".
# RUNNING_DURATION examples:
#   "34:12"      means 34 min 12 sec
#   "34m12s"     means 34 min 12 sec
#   "34 min 12 s"
#   "34.2"       means 34.2 min
# Set either one to None if you do not want to mark a running period.
RUNNING_START_TIME = "00:00:00"
RUNNING_DURATION = "00:00"

# Color used for running period in PDF plots.
RUNNING_COLOR = "purple"

BANDPASS_LOW = 5
BANDPASS_HIGH = 80

MIN_HR_BPM = 250
MAX_HR_BPM = 850

ADAPTIVE_WINDOW_SECONDS = 5

PEAK_THRESHOLD_SD = 0.8
PEAK_PROMINENCE_SD = 0.25
MIN_PEAK_DISTANCE_SEC = 0.06

ARTIFACT_SD = 40
ARTIFACT_DILATION_SEC = 0.15

step("User settings loaded")
step(f"FILE_PATH = {FILE_PATH}")
step(f"RUNNING_START_TIME = {RUNNING_START_TIME}")
step(f"RUNNING_DURATION = {RUNNING_DURATION}")
step(f"PAGE_SECONDS = {PAGE_SECONDS}")


# ============================================================
# Helper functions
# ============================================================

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


def robust_sd(x):
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    return 1.4826 * mad


def bandpass_filter(signal, fs, lowcut, highcut, order=3):
    nyquist = fs / 2
    b, a = butter(
        order,
        [lowcut / nyquist, highcut / nyquist],
        btype="band"
    )
    return filtfilt(b, a, signal)


def make_bad_segment_mask(ecg_filtered, fs):
    global_rsd = robust_sd(ecg_filtered)
    global_med = np.nanmedian(ecg_filtered)

    artifact_mask = np.abs(ecg_filtered - global_med) > ARTIFACT_SD * global_rsd

    dilation_samples = int(ARTIFACT_DILATION_SEC * fs)

    if dilation_samples > 0:
        artifact_mask = binary_dilation(
            artifact_mask,
            structure=np.ones(dilation_samples, dtype=bool)
        )

    flat_mask = np.zeros(len(ecg_filtered), dtype=bool)

    bad_mask = artifact_mask | flat_mask

    return bad_mask, artifact_mask, flat_mask


def detect_r_peaks_adaptive(ecg_filtered, fs, bad_mask):
    def run_detection(signal_for_detection):
        min_distance_samples = int(fs * MIN_PEAK_DISTANCE_SEC)
        window_samples = int(ADAPTIVE_WINDOW_SECONDS * fs)

        all_peaks = []

        for start in range(0, len(signal_for_detection), window_samples):
            end = min(start + window_samples, len(signal_for_detection))

            segment = signal_for_detection[start:end]
            bad_segment = bad_mask[start:end]

            if len(segment) < fs:
                continue

            good_segment = segment[~bad_segment]

            if len(good_segment) < fs:
                continue

            low_clip = np.nanpercentile(good_segment, 5)
            high_clip = np.nanpercentile(good_segment, 95)
            clipped = np.clip(good_segment, low_clip, high_clip)

            med = np.nanmedian(clipped)
            rsd = robust_sd(clipped)

            if rsd <= 0 or np.isnan(rsd):
                continue

            threshold = med + PEAK_THRESHOLD_SD * rsd
            prominence = PEAK_PROMINENCE_SD * rsd

            peaks, _ = find_peaks(
                segment,
                distance=min_distance_samples,
                height=threshold,
                prominence=prominence
            )

            peaks = peaks[~bad_segment[peaks]]

            all_peaks.extend(peaks + start)

        return np.array(sorted(set(all_peaks)), dtype=int)

    peaks_pos = run_detection(ecg_filtered)
    peaks_neg = run_detection(-ecg_filtered)

    def score_peaks(peaks):
        if len(peaks) < 10:
            return 0

        peak_times = peaks / fs
        rr = np.diff(peak_times)

        min_rr = 60 / MAX_HR_BPM
        max_rr = 60 / MIN_HR_BPM

        valid_rr = (rr >= min_rr) & (rr <= max_rr)

        return np.sum(valid_rr)

    score_pos = score_peaks(peaks_pos)
    score_neg = score_peaks(peaks_neg)

    if score_neg > score_pos:
        return peaks_neg, "negative", score_neg, score_pos
    else:
        return peaks_pos, "positive", score_neg, score_pos


def calculate_minute_hr(
    peak_times,
    good_mask,
    fs,
    total_duration_sec,
    segment_start_datetime
):
    """
    Calculate one HR value per real clock minute.

    Output columns requested:
      - real_data_time: the true data timestamp for the start of each minute
      - hr_bpm: HR for that minute

    Extra QC columns are kept because they are useful for checking whether a
    minute has too little clean signal.
    """
    rows = []
    number_of_minutes = int(np.ceil(total_duration_sec / 60))

    for minute_idx in range(number_of_minutes):
        start_sec = minute_idx * 60
        end_sec = min((minute_idx + 1) * 60, total_duration_sec)

        start_idx = int(start_sec * fs)
        end_idx = min(int(end_sec * fs), len(good_mask))

        good_seconds = np.sum(good_mask[start_idx:end_idx]) / fs

        peaks_in_minute = peak_times[
            (peak_times >= start_sec) &
            (peak_times < end_sec)
        ]

        if good_seconds >= 10:
            hr_bpm = len(peaks_in_minute) / good_seconds * 60
        else:
            hr_bpm = np.nan

        real_data_time = segment_start_datetime + pd.to_timedelta(start_sec, unit="s")

        rows.append({
            "real_data_time": real_data_time,
            "hr_bpm": hr_bpm,
            "minute": minute_idx + 1,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "good_seconds": good_seconds,
            "bad_seconds": (end_sec - start_sec) - good_seconds,
            "peak_count": len(peaks_in_minute)
        })

    return pd.DataFrame(rows)


def calculate_event_aligned_hr(
    peak_times,
    good_mask,
    fs,
    total_duration_sec,
    event_sec,
    minutes_before=10,
    minutes_after=10
):
    """Calculate 1-min HR windows aligned to an event at time zero."""
    rows = []

    for relative_minute in range(-minutes_before, minutes_after):
        start_sec = event_sec + relative_minute * 60
        end_sec = start_sec + 60

        full_window_available = start_sec >= 0 and end_sec <= total_duration_sec
        clipped_start_sec = max(0.0, start_sec)
        clipped_end_sec = min(float(total_duration_sec), end_sec)

        if clipped_end_sec <= clipped_start_sec:
            good_seconds = 0.0
            peak_count = 0
            hr_bpm = np.nan
        else:
            start_idx = max(0, int(np.floor(clipped_start_sec * fs)))
            end_idx = min(len(good_mask), int(np.ceil(clipped_end_sec * fs)))
            good_seconds = np.sum(good_mask[start_idx:end_idx]) / fs

            peaks_in_window = peak_times[
                (peak_times >= clipped_start_sec) &
                (peak_times < clipped_end_sec)
            ]
            peak_count = len(peaks_in_window)
            hr_bpm = peak_count / good_seconds * 60 if good_seconds >= 10 else np.nan

        rows.append({
            "relative_minute": relative_minute,
            "window_center_relative_min": relative_minute + 0.5,
            "window_start_relative_min": relative_minute,
            "window_end_relative_min": relative_minute + 1,
            "start_sec_from_recording": start_sec,
            "end_sec_from_recording": end_sec,
            "good_seconds": good_seconds,
            "bad_seconds": max(0.0, 60.0 - good_seconds),
            "peak_count": peak_count,
            "hr_bpm": hr_bpm,
            "full_window_available": full_window_available
        })

    return pd.DataFrame(rows)


def calculate_event_summary(aligned_hr_df):
    """Calculate pre-event, post-event, and delta HR summary values."""
    pre = aligned_hr_df[aligned_hr_df["window_center_relative_min"] < 0]["hr_bpm"].dropna()
    post = aligned_hr_df[aligned_hr_df["window_center_relative_min"] > 0]["hr_bpm"].dropna()

    def mean_sem(values):
        if len(values) == 0:
            return np.nan, np.nan
        mean = values.mean()
        sem = values.sem() if len(values) > 1 else np.nan
        return mean, sem

    pre_mean, pre_sem = mean_sem(pre)
    post_mean, post_sem = mean_sem(post)

    return {
        "pre_mean": pre_mean,
        "pre_sem": pre_sem,
        "post_mean": post_mean,
        "post_sem": post_sem,
        "delta_hr": post_mean - pre_mean if not (pd.isna(pre_mean) or pd.isna(post_mean)) else np.nan,
        "pre_n": len(pre),
        "post_n": len(post),
    }


def make_event_aligned_plot(aligned_hr_df, output_path, event_dt, event_label):
    """Save one event-aligned HR plot using window centers."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        aligned_hr_df["window_center_relative_min"],
        aligned_hr_df["hr_bpm"],
        marker="o",
        linewidth=1.5
    )
    ax.axvline(0, linestyle="--", linewidth=1.2, label=event_label)
    ax.set_xlim(-10, 10)
    ax.set_xticks(np.arange(-10, 11, 1))
    ax.set_xlabel(f"Time relative to {event_label.lower()} (min)")
    ax.set_ylabel("HR (bpm)")
    ax.set_title(
        f"HR aligned to {event_label.lower()}\n"
        f"{event_label} = {event_dt.strftime('%Y-%m-%d %H:%M:%S')}"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def make_start_stop_comparison_plot(
    start_df,
    stop_df,
    output_png,
    output_pdf,
    running_start_dt,
    running_stop_dt
):
    """Create side-by-side Running Start and Running Stop HR panels."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    panels = [
        (axes[0], start_df, "Running Start", running_start_dt),
        (axes[1], stop_df, "Running Stop", running_stop_dt),
    ]

    all_hr = pd.concat([start_df["hr_bpm"], stop_df["hr_bpm"]]).dropna()
    if len(all_hr) > 0:
        padding = max(10.0, 0.05 * (all_hr.max() - all_hr.min() if all_hr.max() > all_hr.min() else all_hr.max()))
        y_limits = (all_hr.min() - padding, all_hr.max() + padding)
    else:
        y_limits = None

    for ax, df_i, label, event_dt in panels:
        ax.plot(
            df_i["window_center_relative_min"],
            df_i["hr_bpm"],
            marker="o",
            linewidth=1.5
        )
        ax.axvline(0, linestyle="--", linewidth=1.2, label=label)
        ax.set_xlim(-10, 10)
        ax.set_xticks(np.arange(-10, 11, 2))
        if y_limits is not None:
            ax.set_ylim(*y_limits)
        ax.set_xlabel(f"Time relative to {label.lower()} (min)")
        ax.set_title(f"{label}\n{event_dt.strftime('%Y-%m-%d %H:%M:%S')}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    axes[0].set_ylabel("HR (bpm)")
    fig.suptitle("Running Start vs Running Stop", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_pdf)
    plt.close(fig)


def format_relative_time(seconds):
    """Format relative seconds as -MM:SS, 0:00, or +MM:SS."""
    sign = "+" if seconds > 0 else "-" if seconds < 0 else ""
    seconds = abs(int(round(seconds)))
    minutes, sec = divmod(seconds, 60)
    return f"{sign}{minutes:02d}:{sec:02d}"


def make_event_aligned_pdf(
    output_pdf,
    t,
    ecg_raw,
    ecg_filtered,
    bad_mask,
    peaks,
    event_dt,
    event_sec,
    event_label,
    aligned_hr_df,
    polarity,
    page_seconds=30,
    minutes_before=10,
    minutes_after=10
):
    """Create one QC PDF around a specified event."""
    requested_start_sec = event_sec - minutes_before * 60
    requested_end_sec = event_sec + minutes_after * 60
    window_start_sec = max(0.0, requested_start_sec)
    window_end_sec = min(float(t[-1]), requested_end_sec)

    if window_end_sec <= window_start_sec:
        raise ValueError(f"The {event_label}-aligned PDF window is outside the recording.")

    window_mask = (t >= window_start_sec) & (t < window_end_sec)
    global_indices = np.where(window_mask)[0]
    if len(global_indices) < 2:
        raise ValueError(f"Not enough ECG samples in the {event_label}-aligned window.")

    start_idx = global_indices[0]
    end_idx = global_indices[-1] + 1
    window_t = t[start_idx:end_idx]
    relative_sec = window_t - event_sec
    window_raw = ecg_raw[start_idx:end_idx]
    window_filtered = ecg_filtered[start_idx:end_idx]
    window_bad = bad_mask[start_idx:end_idx]

    peak_mask = (peaks >= start_idx) & (peaks < end_idx)
    window_peaks = peaks[peak_mask] - start_idx
    peak_relative_sec = relative_sec[window_peaks]

    available_start_rel = relative_sec[0]
    available_end_rel = relative_sec[-1]
    summary = calculate_event_summary(aligned_hr_df)

    with PdfPages(output_pdf) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle(f"{event_label}-Aligned ECG QC Report", fontsize=16)

        text_lines = [
            f"{event_label} (time zero): {event_dt.strftime('%Y-%m-%d %H:%M:%S')}",
            f"Requested PDF window: -{minutes_before} to +{minutes_after} min",
            f"Available ECG window: {format_relative_time(available_start_rel)} to {format_relative_time(available_end_rel)}",
            f"Page length: {page_seconds} s",
            f"Selected ECG polarity: {polarity}",
            f"Detected peaks in displayed window: {len(window_peaks)}",
            "",
            f"Pre-event HR (-10 to 0 min): {summary['pre_mean']:.1f} +/- {summary['pre_sem']:.1f} bpm (n={summary['pre_n']})",
            f"Post-event HR (0 to +10 min): {summary['post_mean']:.1f} +/- {summary['post_sem']:.1f} bpm (n={summary['post_n']})",
            f"Delta HR (post - pre): {summary['delta_hr']:.1f} bpm",
            "",
            "Window center    HR (bpm)    Good sec    Peaks    Full minute",
            "-" * 72,
        ]

        for _, row in aligned_hr_df.iterrows():
            hr_text = "NaN" if pd.isna(row["hr_bpm"]) else f"{row['hr_bpm']:.1f}"
            text_lines.append(
                f"{row['window_center_relative_min']:>+8.1f}"
                f"{hr_text:>14}"
                f"{row['good_seconds']:>12.1f}"
                f"{int(row['peak_count']):>9d}"
                f"{str(bool(row['full_window_available'])):>15}"
            )

        fig.text(0.06, 0.92, "\n".join(text_lines), va="top", ha="left", fontsize=9, family="monospace")
        plt.axis("off")
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 6))
        ax.plot(
            aligned_hr_df["window_center_relative_min"],
            aligned_hr_df["hr_bpm"],
            marker="o",
            linewidth=1.5
        )
        ax.axvline(0, linestyle="--", linewidth=1.2, label=event_label)
        ax.set_xlim(-minutes_before, minutes_after)
        ax.set_xticks(np.arange(-minutes_before, minutes_after + 1, 1))
        ax.set_xlabel(f"Time relative to {event_label.lower()} (min)")
        ax.set_ylabel("HR (bpm)")
        ax.set_title(f"1-min HR plotted at window centers; {event_label.lower()} = 0 min")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        first_page_start = -minutes_before * 60
        last_page_end = minutes_after * 60
        page_starts = np.arange(first_page_start, last_page_end, page_seconds)

        for page_number, page_start_rel in enumerate(page_starts, start=1):
            page_end_rel = min(page_start_rel + page_seconds, last_page_end)
            page_mask = (relative_sec >= page_start_rel) & (relative_sec < page_end_rel)
            if np.sum(page_mask) < 10:
                continue

            page_peak_mask = (peak_relative_sec >= page_start_rel) & (peak_relative_sec < page_end_rel)
            page_peaks = window_peaks[page_peak_mask]

            fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
            axes[0].plot(relative_sec[page_mask], window_raw[page_mask], linewidth=0.35)
            shade_bad_segments(axes[0], relative_sec, page_mask, window_bad)
            axes[0].axvline(0, linestyle="--", linewidth=1.0)
            axes[0].set_ylabel("Raw ECG")
            axes[0].set_title(f"Raw ECG | {format_relative_time(page_start_rel)} to {format_relative_time(page_end_rel)}")
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(relative_sec[page_mask], window_filtered[page_mask], linewidth=0.35, label="Filtered ECG")
            shade_bad_segments(axes[1], relative_sec, page_mask, window_bad)
            axes[1].axvline(0, linestyle="--", linewidth=1.0, label=event_label)

            if len(page_peaks) > 0:
                axes[1].scatter(relative_sec[page_peaks], window_filtered[page_peaks], s=4, color="red", label="Detected R peaks")

            axes[1].set_ylabel("Filtered ECG")
            axes[1].set_xlabel(f"Time relative to {event_label.lower()} (seconds)")
            axes[1].set_title("Filtered ECG with detected R peaks")
            axes[1].grid(True, alpha=0.3)
            axes[1].legend(loc="upper right")

            for ax in axes:
                ax.set_xlim(page_start_rel, page_end_rel)

            fig.suptitle(
                f"{event_label}-aligned ECG | {format_relative_time(page_start_rel)} to {format_relative_time(page_end_rel)} | "
                f"ECG page {page_number}/{len(page_starts)}",
                fontsize=12
            )
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def parse_duration_to_seconds(text):
    """
    Parse running duration.

    Accepted examples:
      "34:12"      -> 34 min 12 sec
      "34m12s"     -> 34 min 12 sec
      "34 min 12 s"
      "34.2"       -> 34.2 min

    A plain number is interpreted as minutes.
    """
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

    minute_match = re.search(
        r"([0-9]+(?:\.[0-9]+)?)\s*(m|min|minute|minutes|分钟)",
        text
    )
    second_match = re.search(
        r"([0-9]+(?:\.[0-9]+)?)\s*(s|sec|second|seconds|秒)",
        text
    )

    total_seconds = 0

    if minute_match:
        total_seconds += float(minute_match.group(1)) * 60

    if second_match:
        total_seconds += float(second_match.group(1))

    if total_seconds > 0:
        return total_seconds

    # Plain number means minutes.
    return float(text) * 60


def get_running_interval(segment_start_datetime):
    """
    Convert RUNNING_START_TIME and RUNNING_DURATION to real datetimes.

    RUNNING_START_TIME is original data clock time, such as "16:07".
    RUNNING_DURATION is duration, such as "34:12" for 34 min 12 sec.
    """
    if RUNNING_START_TIME is None or RUNNING_DURATION is None:
        return None, None

    date0 = segment_start_datetime.date()

    running_start_dt = pd.to_datetime(
        f"{date0} {RUNNING_START_TIME}",
        format="%Y-%m-%d %H:%M"
    )

    running_duration_seconds = parse_duration_to_seconds(RUNNING_DURATION)

    running_end_dt = running_start_dt + pd.to_timedelta(
        running_duration_seconds,
        unit="s"
    )

    return running_start_dt, running_end_dt


def add_running_flag(minute_hr_df, running_start_dt, running_end_dt):
    minute_hr_df = minute_hr_df.copy()

    if running_start_dt is None or running_end_dt is None:
        minute_hr_df["is_running"] = False
    else:
        minute_hr_df["is_running"] = (
            (minute_hr_df["real_data_time"] >= running_start_dt) &
            (minute_hr_df["real_data_time"] < running_end_dt)
        )

    return minute_hr_df


def highlight_running_rows_in_excel(excel_path, running_column_name="is_running"):
    """
    Highlight rows in Excel where is_running is True.
    """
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


def shade_bad_segments(ax, x_values, page_mask, bad_mask_chunk):
    page_x = x_values[page_mask]
    page_bad = bad_mask_chunk[page_mask]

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
            ax.axvspan(start_bad, end_bad, alpha=0.15)
            in_bad = False


def make_chunk_pdf(
    output_pdf,
    chunk_t,
    chunk_raw,
    chunk_filtered,
    chunk_bad_mask,
    chunk_peaks,
    chunk_start_min,
    chunk_end_min,
    mean_minute_hr,
    median_minute_hr,
    polarity,
    header_lines,
    minute_hr_df,
    segment_start_datetime,
    running_start_dt=None,
    running_end_dt=None
):
    with PdfPages(output_pdf) as pdf:

        fig = plt.figure(figsize=(11, 8.5))

        fig.suptitle(
            f"ECG QC Report\n{chunk_start_min:.1f}-{chunk_end_min:.1f} min",
            fontsize=14
        )

        chunk_minute_mask = (
            (minute_hr_df["start_sec"] >= chunk_start_min * 60) &
            (minute_hr_df["start_sec"] < chunk_end_min * 60)
        )

        chunk_minute_df = minute_hr_df[chunk_minute_mask]

        running_text = "None"
        if running_start_dt is not None and running_end_dt is not None:
            running_text = f"{running_start_dt.strftime('%H:%M:%S')} to {running_end_dt.strftime('%H:%M:%S')}"

        text_lines = [
            f"Time window: {chunk_start_min:.2f} to {chunk_end_min:.2f} min",
            f"Running window: {running_text}",
            f"Mean 1-min HR over full recording: {mean_minute_hr:.1f} bpm",
            f"Median 1-min HR over full recording: {median_minute_hr:.1f} bpm",
            f"Detected R peaks in this 10-min chunk: {len(chunk_peaks)}",
            f"Selected ECG polarity: {polarity}",
            "",
            "Minute HR in this 10-min chunk:",
            "-" * 60,
        ]

        for _, row in chunk_minute_df.iterrows():
            text_lines.append(
                f"Minute {int(row['minute']):02d}: "
                f"{row['hr_bpm']:.1f} bpm, "
                f"{int(row['peak_count'])} peaks, "
                f"{row['good_seconds']:.1f}s good"
            )

        text_lines.extend(["", "First header lines:", "-" * 60])
        text_lines.extend(header_lines[:15])

        fig.text(
            0.05,
            0.95,
            "\n".join(text_lines),
            va="top",
            ha="left",
            fontsize=9,
            family="monospace"
        )

        plt.axis("off")
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(
            minute_hr_df["real_data_time"],
            minute_hr_df["hr_bpm"],
            marker="o",
            linewidth=1.2,
            label="Non-running"
        )

        if running_start_dt is not None and running_end_dt is not None:
            running_minute_df = minute_hr_df[minute_hr_df["is_running"]]
            ax.axvspan(running_start_dt, running_end_dt, alpha=0.12, color=RUNNING_COLOR, label="Running period")

            if len(running_minute_df) > 0:
                ax.plot(
                    running_minute_df["real_data_time"],
                    running_minute_df["hr_bpm"],
                    marker="o",
                    linewidth=2.0,
                    color=RUNNING_COLOR,
                    label="Running HR"
                )

        # X axis uses real data time, with one tick every 10 minutes.
        ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=10))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

        ax.set_xlabel("Real data time")
        ax.set_ylabel("HR (bpm)")
        ax.set_title("Minute-by-minute HR over Full Recording")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

        fig.autofmt_xdate()
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        total_time = chunk_t[-1]
        num_pages = int(np.ceil(total_time / PAGE_SECONDS))

        for page_idx in range(num_pages):
            page_start = page_idx * PAGE_SECONDS
            page_end = min((page_idx + 1) * PAGE_SECONDS, total_time)

            page_mask = (chunk_t >= page_start) & (chunk_t < page_end)

            if np.sum(page_mask) < 10:
                continue

            # Convert this page's sample times back to real original data time.
            absolute_seconds = chunk_start_min * 60 + chunk_t
            page_real_time = segment_start_datetime + pd.to_timedelta(absolute_seconds, unit="s")

            if running_start_dt is not None and running_end_dt is not None:
                running_page_mask = page_mask & (page_real_time >= running_start_dt) & (page_real_time < running_end_dt)
            else:
                running_page_mask = np.zeros(len(chunk_t), dtype=bool)

            page_peak_mask = (
                (chunk_t[chunk_peaks] >= page_start) &
                (chunk_t[chunk_peaks] < page_end)
            )

            page_peaks = chunk_peaks[page_peak_mask]
            peak_absolute_seconds = chunk_start_min * 60 + chunk_t[page_peaks]
            peak_real_time = segment_start_datetime + pd.to_timedelta(peak_absolute_seconds, unit="s")

            page_start_dt = segment_start_datetime + pd.to_timedelta(chunk_start_min * 60 + page_start, unit="s")
            page_end_dt = segment_start_datetime + pd.to_timedelta(chunk_start_min * 60 + page_end, unit="s")

            fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

            axes[0].plot(
                page_real_time[page_mask],
                chunk_raw[page_mask],
                linewidth=0.35
            )
            if np.any(running_page_mask):
                axes[0].plot(
                    page_real_time[running_page_mask],
                    chunk_raw[running_page_mask],
                    linewidth=0.8,
                    color=RUNNING_COLOR,
                    label="Running period"
                )
                axes[0].legend(loc="upper right")
            shade_bad_segments(axes[0], page_real_time, page_mask, chunk_bad_mask)
            axes[0].set_ylabel("Raw ECG")
            axes[0].set_title(f"Raw ECG | {page_start_dt.strftime('%H:%M:%S')}-{page_end_dt.strftime('%H:%M:%S')}")
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(
                page_real_time[page_mask],
                chunk_filtered[page_mask],
                linewidth=0.35,
                label="Filtered ECG"
            )
            if np.any(running_page_mask):
                axes[1].plot(
                    page_real_time[running_page_mask],
                    chunk_filtered[running_page_mask],
                    linewidth=0.8,
                    color=RUNNING_COLOR,
                    label="Running period"
                )
            shade_bad_segments(axes[1], page_real_time, page_mask, chunk_bad_mask)

            if len(page_peaks) > 0:
                axes[1].scatter(
                    peak_real_time,
                    chunk_filtered[page_peaks],
                    s=4,
                    color="red",
                    label="Detected R peaks"
                )

            axes[1].set_ylabel("Filtered ECG")
            axes[1].set_xlabel("Original data time")
            axes[1].set_title("Filtered ECG with Detected R Peaks")
            axes[1].legend(loc="upper right")
            axes[1].grid(True, alpha=0.3)

            for ax_i in axes:
                ax_i.xaxis.set_major_locator(mdates.SecondLocator(interval=5))
                ax_i.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))

            fig.autofmt_xdate()

            fig.suptitle(
                f"Chunk {chunk_start_min:.1f}-{chunk_end_min:.1f} min | "
                f"{page_start_dt.strftime('%H:%M:%S')}-{page_end_dt.strftime('%H:%M:%S')} | "
                f"Page {page_idx + 1}/{num_pages}",
                fontsize=12
            )

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


# ============================================================
# Select file
# ============================================================

step("STEP 8: checking FILE_PATH")
file_path = os.path.expanduser(FILE_PATH.strip())

if not file_path or file_path == "PASTE_YOUR_DSI_ASCII_FILE_PATH_HERE":
    raise ValueError(
        "Please paste the complete DSI ASCII file path into FILE_PATH near the top of the code."
    )

step(f"Input path: {file_path}")
step(f"File exists: {os.path.isfile(file_path)}")

if not os.path.isfile(file_path):
    raise FileNotFoundError(
        f"The file does not exist:\n{file_path}\n\n"
        "Please check the path, filename, extension, and whether the OneDrive file is downloaded locally."
    )

file_size_gb = os.path.getsize(file_path) / (1024 ** 3)
step(f"Input file size: {file_size_gb:.3f} GB")
step("STEP 9: input file check completed")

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
df = pd.read_csv(
    file_path,
    skiprows=data_start_line,
    low_memory=False
)
step(f"STEP 14: read_csv completed in {(time.time() - read_start) / 60:.2f} min; rows loaded: {len(df):,}")

df.columns = df.columns.str.strip()

print("\nColumns:")
print(df.columns)

time_raw = df.iloc[:, 0].astype(str).str.strip()
ecg_raw = pd.to_numeric(df.iloc[:, 1], errors="coerce")

time_datetime = pd.to_datetime(
    time_raw,
    format="%m/%d/%Y %I:%M:%S.%f %p",
    errors="coerce"
)

first_valid_index = time_datetime.first_valid_index()

if first_valid_index is None:
    raise ValueError("Could not parse time column.")

first_time = time_datetime.iloc[first_valid_index]
time_sec = (time_datetime - first_time).dt.total_seconds()

valid = time_sec.notna() & ecg_raw.notna()

time_sec = time_sec[valid].to_numpy()
ecg_raw = ecg_raw[valid].to_numpy()

print("\nData summary:")
print(f"Valid data points: {len(ecg_raw)}")
print(f"Total duration: {time_sec[-1] / 60:.2f} min")
print(f"Raw ECG range: {np.nanmin(ecg_raw):.4f} to {np.nanmax(ecg_raw):.4f}")
step("STEP 15: timestamps and ECG column parsed")


# ============================================================
# Select full recording
# ============================================================

# Use the whole file. t is still relative seconds from the first valid data point,
# while segment_start_datetime lets us convert each minute back to real clock time.
start_time = 0
end_time = time_sec[-1]

segment_mask = (time_sec >= start_time) & (time_sec <= end_time)

t = time_sec[segment_mask] - start_time
ecg = ecg_raw[segment_mask]
segment_start_datetime = first_time + pd.to_timedelta(start_time, unit="s")

print("\nSelected segment:")
print("Mode: full recording")
print(f"Start time from file beginning: {start_time:.2f} s")
print(f"End time from file beginning: {end_time:.2f} s")
print(f"Segment duration: {t[-1] / 60:.2f} min")
print(f"Segment data points: {len(ecg)}")
print(f"Segment real start time: {segment_start_datetime}")

print("\nRunning settings from code:")
print(f"RUNNING_START_TIME = {RUNNING_START_TIME}")
print(f"RUNNING_DURATION   = {RUNNING_DURATION}")
step("STEP 16: full-recording segment prepared")


# ============================================================
# Filter ECG
# ============================================================

step("STEP 17: starting ECG band-pass filtering")
filter_start = time.time()
ecg_filtered = bandpass_filter(ecg, FS, BANDPASS_LOW, BANDPASS_HIGH)
step(f"STEP 18: filtering completed in {time.time() - filter_start:.1f} s")


# ============================================================
# Bad segment detection
# ============================================================

step("STEP 19: starting artifact-mask calculation")
bad_mask, artifact_mask, flat_mask = make_bad_segment_mask(ecg_filtered, FS)
good_mask = ~bad_mask

print("\nBad segment detection:")
print(f"Bad samples: {np.sum(bad_mask)}")
print(f"Bad percentage: {100 * np.sum(bad_mask) / len(bad_mask):.3f}%")
print(f"Artifact samples: {np.sum(artifact_mask)}")
print(f"Flat/low-signal samples: {np.sum(flat_mask)}")
step("STEP 20: artifact-mask calculation completed")


# ============================================================
# Detect R peaks
# ============================================================

step("STEP 21: starting adaptive R-peak detection; this may take several minutes")
peak_start = time.time()
peaks, polarity, score_neg, score_pos = detect_r_peaks_adaptive(
    ecg_filtered,
    FS,
    bad_mask
)
step(f"STEP 22: R-peak detection completed in {(time.time() - peak_start) / 60:.2f} min")

peak_times = t[peaks]

step("STEP 23: calculating full-recording minute HR")
minute_hr_df = calculate_minute_hr(
    peak_times=peak_times,
    good_mask=good_mask,
    fs=FS,
    total_duration_sec=t[-1],
    segment_start_datetime=segment_start_datetime
)

step("STEP 24: calculating running start and running stop times")
running_start_dt, running_end_dt = get_running_interval(segment_start_datetime)
minute_hr_df = add_running_flag(minute_hr_df, running_start_dt, running_end_dt)

running_start_hr_df = None
running_stop_hr_df = None

if running_start_dt is not None and running_end_dt is not None:
    print(f"\nRunning period marked: {running_start_dt} to {running_end_dt}")
    print(f"Running duration: {parse_duration_to_seconds(RUNNING_DURATION) / 60:.3f} min")

    running_start_sec = (running_start_dt - segment_start_datetime).total_seconds()
    running_end_sec = (running_end_dt - segment_start_datetime).total_seconds()

    step("STEP 25: calculating HR aligned to running start from -10 to +10 min")
    running_start_hr_df = calculate_event_aligned_hr(
        peak_times=peak_times,
        good_mask=good_mask,
        fs=FS,
        total_duration_sec=t[-1],
        event_sec=running_start_sec,
        minutes_before=10,
        minutes_after=10
    )

    step("STEP 26: calculating HR aligned to running stop from -10 to +10 min")
    running_stop_hr_df = calculate_event_aligned_hr(
        peak_times=peak_times,
        good_mask=good_mask,
        fs=FS,
        total_duration_sec=t[-1],
        event_sec=running_end_sec,
        minutes_before=10,
        minutes_after=10
    )

    for df_i, event_dt in [
        (running_start_hr_df, running_start_dt),
        (running_stop_hr_df, running_end_dt),
    ]:
        df_i["window_start_real_time"] = event_dt + pd.to_timedelta(df_i["window_start_relative_min"], unit="min")
        df_i["window_end_real_time"] = event_dt + pd.to_timedelta(df_i["window_end_relative_min"], unit="min")

    step("STEP 27: both aligned HR calculations completed")
else:
    print("\nNo running period marked.")

mean_minute_hr = minute_hr_df["hr_bpm"].mean(skipna=True)
median_minute_hr = minute_hr_df["hr_bpm"].median(skipna=True)

print("\nPeak detection summary:")
print(f"Selected ECG polarity: {polarity}")
print(f"Positive polarity score: {score_pos}")
print(f"Negative polarity score: {score_neg}")
print(f"Detected peaks: {len(peaks)}")
print(f"Mean of full-recording 1-min HR values: {mean_minute_hr:.1f} bpm")
print(f"Median of full-recording 1-min HR values: {median_minute_hr:.1f} bpm")

# ============================================================
# Output folders
# ============================================================
input_folder = os.path.dirname(file_path)
base_name = os.path.splitext(os.path.basename(file_path))[0]
output_folder = os.path.join(input_folder, f"{base_name}_RunningStart_RunningStop_Aligned_Output")
start_folder = os.path.join(output_folder, "RunningStart")
stop_folder = os.path.join(output_folder, "RunningStop")

step("STEP 28: creating output folders")
os.makedirs(start_folder, exist_ok=True)
os.makedirs(stop_folder, exist_ok=True)
step(f"Output folder: {output_folder}")

aligned_export_columns = [
    "relative_minute",
    "window_center_relative_min",
    "window_start_relative_min",
    "window_end_relative_min",
    "window_start_real_time",
    "window_end_real_time",
    "hr_bpm",
    "good_seconds",
    "bad_seconds",
    "peak_count",
    "full_window_available"
]

if running_start_hr_df is not None and running_stop_hr_df is not None:
    # Running Start outputs
    start_csv = os.path.join(start_folder, f"{base_name}_RunningStart_HR_-10_to_+10min.csv")
    start_excel = os.path.join(start_folder, f"{base_name}_RunningStart_HR_-10_to_+10min.xlsx")
    start_png = os.path.join(start_folder, f"{base_name}_RunningStart_HR_-10_to_+10min.png")
    start_pdf = os.path.join(start_folder, f"{base_name}_RunningStart_QC_-10_to_+10min.pdf")

    step("STEP 29: exporting Running Start CSV, Excel, PNG, and QC PDF")
    running_start_hr_df[aligned_export_columns].to_csv(start_csv, index=False)
    running_start_hr_df[aligned_export_columns].to_excel(start_excel, index=False)
    make_event_aligned_plot(running_start_hr_df, start_png, running_start_dt, "Running Start")
    make_event_aligned_pdf(
        output_pdf=start_pdf,
        t=t,
        ecg_raw=ecg,
        ecg_filtered=ecg_filtered,
        bad_mask=bad_mask,
        peaks=peaks,
        event_dt=running_start_dt,
        event_sec=running_start_sec,
        event_label="Running Start",
        aligned_hr_df=running_start_hr_df,
        polarity=polarity,
        page_seconds=PAGE_SECONDS,
        minutes_before=10,
        minutes_after=10
    )

    # Running Stop outputs
    stop_csv = os.path.join(stop_folder, f"{base_name}_RunningStop_HR_-10_to_+10min.csv")
    stop_excel = os.path.join(stop_folder, f"{base_name}_RunningStop_HR_-10_to_+10min.xlsx")
    stop_png = os.path.join(stop_folder, f"{base_name}_RunningStop_HR_-10_to_+10min.png")
    stop_pdf = os.path.join(stop_folder, f"{base_name}_RunningStop_QC_-10_to_+10min.pdf")

    step("STEP 30: exporting Running Stop CSV, Excel, PNG, and QC PDF")
    running_stop_hr_df[aligned_export_columns].to_csv(stop_csv, index=False)
    running_stop_hr_df[aligned_export_columns].to_excel(stop_excel, index=False)
    make_event_aligned_plot(running_stop_hr_df, stop_png, running_end_dt, "Running Stop")
    make_event_aligned_pdf(
        output_pdf=stop_pdf,
        t=t,
        ecg_raw=ecg,
        ecg_filtered=ecg_filtered,
        bad_mask=bad_mask,
        peaks=peaks,
        event_dt=running_end_dt,
        event_sec=running_end_sec,
        event_label="Running Stop",
        aligned_hr_df=running_stop_hr_df,
        polarity=polarity,
        page_seconds=PAGE_SECONDS,
        minutes_before=10,
        minutes_after=10
    )

    # Side-by-side comparison
    comparison_png = os.path.join(output_folder, f"{base_name}_HR_Start_vs_Stop.png")
    comparison_pdf = os.path.join(output_folder, f"{base_name}_HR_Start_vs_Stop.pdf")
    step("STEP 31: creating side-by-side Running Start vs Running Stop figure")
    make_start_stop_comparison_plot(
        start_df=running_start_hr_df,
        stop_df=running_stop_hr_df,
        output_png=comparison_png,
        output_pdf=comparison_pdf,
        running_start_dt=running_start_dt,
        running_stop_dt=running_end_dt
    )

    # Summary statistics table
    start_summary = calculate_event_summary(running_start_hr_df)
    stop_summary = calculate_event_summary(running_stop_hr_df)
    summary_df = pd.DataFrame([
        {
            "event": "Running Start",
            "pre_mean_bpm": start_summary["pre_mean"],
            "pre_sem_bpm": start_summary["pre_sem"],
            "post_mean_bpm": start_summary["post_mean"],
            "post_sem_bpm": start_summary["post_sem"],
            "delta_hr_bpm": start_summary["delta_hr"],
            "pre_n": start_summary["pre_n"],
            "post_n": start_summary["post_n"],
        },
        {
            "event": "Running Stop",
            "pre_mean_bpm": stop_summary["pre_mean"],
            "pre_sem_bpm": stop_summary["pre_sem"],
            "post_mean_bpm": stop_summary["post_mean"],
            "post_sem_bpm": stop_summary["post_sem"],
            "delta_hr_bpm": stop_summary["delta_hr"],
            "pre_n": stop_summary["pre_n"],
            "post_n": stop_summary["post_n"],
        }
    ])
    summary_csv = os.path.join(output_folder, f"{base_name}_Start_Stop_HR_summary.csv")
    summary_excel = os.path.join(output_folder, f"{base_name}_Start_Stop_HR_summary.xlsx")
    summary_df.to_csv(summary_csv, index=False)
    summary_df.to_excel(summary_excel, index=False)

    step("STEP 32: all Running Start and Running Stop outputs completed")
    print("\nCreated files:")
    print(f"Running Start folder:\n{start_folder}")
    print(f"Running Stop folder:\n{stop_folder}")
    print(f"Comparison PNG:\n{comparison_png}")
    print(f"Comparison PDF:\n{comparison_pdf}")
    print(f"Summary Excel:\n{summary_excel}")
else:
    print("\nAligned outputs were not created because running start/duration was not defined.")

step("STEP 34: ALL ANALYSIS COMPLETED SUCCESSFULLY")
print("\nDone.", flush=True)
print(f"All output files saved to:\n{output_folder}", flush=True)

