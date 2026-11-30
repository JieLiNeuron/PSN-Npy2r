#!/usr/bin/env python3
"""
Resp_batch_pretty_strict_peaks.py

Batch-process airflow (respiration) files in a folder:
 - analyze first 30 s
 - compute RR (bpm) per 5 s window (full windows only)
 - baseline = mean of first two windows (0-10 s)
 - robust peak detection with:
     (1) window amplitude gating (skip detection if window too quiet)
     (2) relative peak height gating (peak must be high within window p2p)
     (3) absolute amplitude gating vs local baseline (reject tiny noise peaks)
 - output:
     * one pretty Excel (one block per file)
     * one PDF per file with 3 stacked plots (raw+peaks / RR / percent change)
"""

import os
import sys
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
from scipy.io import loadmat

from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

# -------------------- USER PARAMETERS --------------------
FS_DEFAULT = 1000.0
TOTAL_SEC = 30.0
WIN_SEC = 5.0

# Respiration band (0-600 bpm => up to 10 Hz). Keep margin.
FILT_LOW = 0.2
FILT_HIGH = 12.0
FILT_ORDER = 2

# Max RR ~600 bpm => min period 0.10 s
MIN_BREATH_PERIOD = 0.10

# Detection thresholds (these are the key ones to prevent tiny-noise peaks)
GLOBAL_P2P_FACTOR = 0.30      # window gating: require seg_p2p >= 0.30 * median_p2p
GLOBAL_RANGE_FRAC = 0.015     # OR seg_p2p >= 1.5% of full_range
PROM_FACTOR = 0.18            # find_peaks prominence = PROM_FACTOR * seg_p2p
PEAK_HEIGHT_REL_MIN = 0.25    # relative height within window dynamic range

# Absolute amplitude gate vs local baseline (strongly recommended)
ABS_AMP_MEDIANP2P_FRAC = 0.10  # abs_amp_thresh >= 0.10 * median_p2p
ABS_AMP_FULLRANGE_FRAC = 0.01  # abs_amp_thresh >= 1% of full_range
LOCAL_BASELINE_SEC = 0.20      # local baseline window half-size (sec), resp is slow so use larger window

# -------------------- Remember last-used folder --------------------
# Config file lives next to this script (works fine even if you move the
# whole folder around; if you move just the .py file elsewhere, it'll just
# start a fresh "last folder" memory).
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".resp_batch_config.json")


def load_last_folder():
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        last = data.get("last_folder", "")
        return last if last and os.path.isdir(last) else ""
    except Exception:
        return ""


def save_last_folder(folder):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"last_folder": folder}, f)
    except Exception as e:
        # Not critical if this fails - just means it won't remember next time.
        print(f"[提示] 无法保存上次选择的文件夹记录：{e}")


# -------------------- Folder picker (robust) --------------------
def pick_folder():
    """
    Try to open a native folder-picker dialog.
    Handles the common reasons the dialog seems to "not show up":
      1) The window opens but is placed BEHIND other windows / off-screen
         -> fixed by forcing topmost + lifting + grabbing focus.
      2) There is no display available at all (headless / some remote
         terminals / some notebook environments) -> tkinter can't even
         create a window, so we fall back to typing the path manually.
      3) The user clicked Cancel or closed the dialog -> we tell them
         clearly instead of silently exiting.
    Also remembers and reuses the last folder you picked, so you don't
    have to browse from scratch every time.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        # Make sure the window actually appears above everything else
        root.attributes("-topmost", True)
        root.lift()
        root.after(100, lambda: root.focus_force())
        root.withdraw()  # hide the empty root window itself, keep only the dialog

        # Open the dialog at the folder used last time, if we have one.
        initial_dir = load_last_folder() or os.path.expanduser("~")

        folder = filedialog.askdirectory(
            title="Select folder containing airflow files",
            parent=root,
            initialdir=initial_dir,
        )
        root.update()
        root.destroy()

        if folder:
            save_last_folder(folder)
            return folder

        print("\n[提示] 没有检测到你选择的文件夹（可能点了取消，或者弹窗被其他窗口挡住了）。")
        print("如果刚才根本没看到弹窗，检查一下任务栏/Dock 里是否多了一个 Python 图标——")
        print("弹窗有时会开在当前窗口后面。也可以尝试直接在下面手动输入路径。\n")

    except Exception as e:
        print(f"\n[提示] 无法打开图形化选择窗口（当前环境可能没有图形界面）：{e}")
        print("将改为手动输入文件夹路径。\n")

    # ---- Fallback: manual path entry ----
    last = load_last_folder()
    prompt = "请手动粘贴/输入文件夹的完整路径"
    prompt += f"（直接回车使用上次的路径：{last}）：" if last else "（直接回车取消）："
    manual = input(prompt).strip().strip('"')

    if not manual and last:
        return last
    if manual:
        save_last_folder(manual)
    return manual if manual else None

# -------------------- Data loader --------------------
def load_data(path, fs_default=FS_DEFAULT):
    ext = os.path.splitext(path)[1].lower()
    t = None
    x = None
    fs = fs_default

    if ext in [".csv", ".txt"]:
        df = pd.read_csv(path, header=None)
        if df.shape[1] == 1:
            x = df.iloc[:, 0].to_numpy(float)
        else:
            t = df.iloc[:, 0].to_numpy(float)
            x = df.iloc[:, 1].to_numpy(float)

    elif ext == ".mat":
        S = loadmat(path)
        keys = [k for k in S.keys() if not k.startswith("__")]

        # try common names
        for k in ["airflow", "flow", "Airflow", "FLOW", "signal", "Signal", "data", "Data", "x"]:
            if k in S:
                v = np.asarray(S[k]).squeeze()
                if v.ndim == 1:
                    x = v.astype(float)
                    break

        # fallback: longest 1D
        if x is None:
            best = None
            best_len = 0
            for k in keys:
                v = np.asarray(S[k]).squeeze()
                if v.ndim == 1 and v.size > best_len:
                    best = v
                    best_len = v.size
            if best is not None:
                x = best.astype(float)

        # optional time
        for k in ["t", "time"]:
            if k in S and x is not None:
                v = np.asarray(S[k]).squeeze()
                if v.ndim == 1 and v.size == x.size:
                    t = v.astype(float)
                    break
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    if x is None:
        raise ValueError("Could not find airflow vector in file.")

    if t is None:
        fs = fs_default
        t = np.arange(x.size) / fs
    else:
        dt = np.diff(t)
        dt = dt[np.isfinite(dt)]
        if dt.size > 0:
            fs = 1.0 / np.median(dt)

    return t, x, fs

# -------------------- Filter --------------------
def bandpass(x, fs, low_hz=FILT_LOW, high_hz=FILT_HIGH, order=FILT_ORDER):
    x = np.asarray(x, dtype=float)
    nyq = 0.5 * fs
    low = max(low_hz / nyq, 1e-9)
    high = min(high_hz / nyq, 0.999999)
    if not (0 < low < high < 1):
        return x
    b, a = butter(order, [low, high], btype="bandpass")
    return filtfilt(b, a, x)

# -------------------- RR computation --------------------
def compute_rr_first30s_5s_strict(t, x, fs):
    """
    Returns:
      t30, x_raw, x_filt, peaks_global, rr, abs_change, pct_change, ws, we, baseline
    """
    n_use = int(min(len(x), round(TOTAL_SEC * fs)))
    t = t[:n_use]
    x_raw = x[:n_use].astype(float)
    if x_raw.size < 3:
        return t, x_raw, x_raw, np.array([], dtype=int), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.nan

    x_filt = bandpass(x_raw, fs)

    win_samp = int(round(WIN_SEC * fs))
    n_full = n_use // win_samp  # full windows only

    # window p2p (detrended) to compute gating thresholds
    p2p_list = []
    for k in range(n_full):
        s = k * win_samp
        e = (k + 1) * win_samp
        seg = x_filt[s:e]
        if seg.size >= 3:
            seg_dt = seg - np.linspace(seg[0], seg[-1], seg.size)
            p2p_list.append(np.ptp(seg_dt))
        else:
            p2p_list.append(0.0)
    p2p_arr = np.array(p2p_list)

    nonzero = p2p_arr[p2p_arr > 0]
    median_p2p = float(np.median(nonzero)) if nonzero.size > 0 else 0.0
    full_range = float(np.ptp(x_filt)) if x_filt.size > 0 else 0.0

    # window amplitude threshold (gating)
    min_amp_threshold = max(median_p2p * GLOBAL_P2P_FACTOR, full_range * GLOBAL_RANGE_FRAC)

    # absolute amplitude threshold vs local baseline (peak-level)
    abs_amp_thresh = max(median_p2p * ABS_AMP_MEDIANP2P_FRAC, full_range * ABS_AMP_FULLRANGE_FRAC)

    # min distance between breaths (in samples)
    base_dist = max(1, int(round(MIN_BREATH_PERIOD * fs)))

    rr = np.full(n_full, np.nan, float)
    ws = np.full(n_full, np.nan, float)
    we = np.full(n_full, np.nan, float)

    peaks_all = []

    # local baseline half-window in samples
    L = max(1, int(round(LOCAL_BASELINE_SEC * fs)))

    for k in range(n_full):
        s = k * win_samp
        e = (k + 1) * win_samp
        ws[k] = t[s]
        we[k] = t[e - 1] + 1.0 / fs

        seg = x_filt[s:e]
        if seg.size < 3:
            rr[k] = 0.0
            continue

        # detrend within window
        seg_dt = seg - np.linspace(seg[0], seg[-1], seg.size)
        seg_p2p = float(np.ptp(seg_dt))

        # (1) window gating: too quiet => no breathing
        if seg_p2p < min_amp_threshold:
            rr[k] = 0.0
            continue

        # find candidate peaks with prominence tied to window amplitude
        prom = PROM_FACTOR * seg_p2p
        dist = min(base_dist, max(1, seg_dt.size - 1))
        locs, _ = find_peaks(seg_dt, distance=dist, prominence=prom)

        if locs.size == 0:
            rr[k] = 0.0
            continue

        # (2) peak gating: relative height + (3) absolute amplitude vs local baseline
        seg_min = float(seg_dt.min())
        good = []
        for idx in locs:
            peak_val = float(seg_dt[idx])

            # relative height in this window
            rel = (peak_val - seg_min) / seg_p2p if seg_p2p > 0 else 0.0
            if rel < PEAK_HEIGHT_REL_MIN:
                continue

            # absolute amplitude vs local baseline (median in ±LOCAL_BASELINE_SEC)
            lo = max(0, idx - L)
            hi = min(seg_dt.size - 1, idx + L)
            local_baseline = float(np.median(seg_dt[lo:hi + 1]))
            if (peak_val - local_baseline) < abs_amp_thresh:
                continue

            good.append(int(idx))

        if len(good) == 0:
            rr[k] = 0.0
            continue

        good = np.array(good, dtype=int)
        peaks_all.extend((good + s).tolist())
        rr[k] = (good.size / WIN_SEC) * 60.0

    peaks_all = np.array(sorted(set(peaks_all)), dtype=int)

    # baseline RR (0-10 s => first two windows)
    if n_full >= 2:
        baseline = float(np.nanmean(rr[:2]))
    else:
        baseline = float(np.nanmean(rr)) if n_full > 0 else np.nan

    abs_change = rr - baseline
    pct_change = np.full_like(rr, np.nan)
    if np.isfinite(baseline) and baseline != 0:
        pct_change = (abs_change / baseline) * 100.0

    return t, x_raw, x_filt, peaks_all, rr, abs_change, pct_change, ws, we, baseline

# -------------------- Plotting --------------------
def save_plot_pdf(pdf_path, t, x_raw, peaks, rr, pct, ws, we):
    fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)

    ax[0].plot(t, x_raw, linewidth=1)
    if peaks.size > 0:
        ax[0].plot(t[peaks], x_raw[peaks], "o", markersize=4, color="tab:orange")
    ax[0].set_ylabel("Airflow (a.u.)")
    ax[0].set_title("Airflow (first 30 s) with detected peaks")
    ax[0].grid(True)

    if len(rr) > 0:
        x_step = np.r_[ws, we[-1]]
        ax[1].step(x_step, np.r_[rr, rr[-1]], where="post", linewidth=2)
    ax[1].set_ylabel("RR (bpm)")
    ax[1].set_title("Respiratory rate (5 s windows)")
    ax[1].grid(True)

    if len(pct) > 0:
        x_step = np.r_[ws, we[-1]]
        ax[2].step(x_step, np.r_[pct, pct[-1]], where="post", linewidth=2)
    ax[2].axhline(0, linestyle="--", linewidth=1)
    ax[2].set_ylabel("Change (%)")
    ax[2].set_xlabel("Time (s)")
    ax[2].set_title("Percent change vs baseline")
    ax[2].grid(True)

    plt.tight_layout()
    fig.savefig(pdf_path)
    plt.close(fig)

# -------------------- Excel formatting --------------------
def set_col_widths(ws, widths):
    for col_idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = w

def apply_border(ws, cell_range):
    thin = Side(style="thin", color="999999")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for row in ws[cell_range]:
        for cell in row:
            cell.border = border

def write_file_block(sheet, start_row, file_name, rows_table):
    header_fill = PatternFill("solid", fgColor="E9EFF7")
    title_fill = PatternFill("solid", fgColor="DCE6F1")
    bold = Font(bold=True)
    center = Alignment(horizontal="center", vertical="center")
    left = Alignment(horizontal="left", vertical="center")

    r = start_row
    sheet.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5)
    c = sheet.cell(row=r, column=1, value=file_name)
    c.font = Font(bold=True, size=12)
    c.fill = title_fill
    c.alignment = left
    r += 1

    headers = ["Window_start_s", "Window_end_s", "RR_bpm", "AbsChange_bpm", "PercentChange"]
    for j, h in enumerate(headers, start=1):
        cell = sheet.cell(row=r, column=j, value=h)
        cell.font = bold
        cell.fill = header_fill
        cell.alignment = center
    r += 1

    for rowvals in rows_table:
        for j, v in enumerate(rowvals, start=1):
            cell = sheet.cell(row=r, column=j, value=v)
            cell.alignment = center
            cell.number_format = "0.000"
        r += 1

    table_top = start_row + 1
    table_bottom = r - 1
    apply_border(sheet, f"A{table_top}:E{table_bottom}")
    r += 1
    return r

# -------------------- Main --------------------
def main():
    folder = pick_folder()
    if not folder:
        print("已取消。")
        return
    if not os.path.isdir(folder):
        print(f"[错误] 这不是一个有效的文件夹路径: {folder}")
        return

    patterns = ["*.csv", "*.txt", "*.mat"]
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(folder, p)))
    files = sorted(files)

    if not files:
        print("No .csv/.txt/.mat files found.")
        return

    out_excel = os.path.join(folder, "Resp_Summary_first30s_5s_pretty.xlsx")
    pdf_dir = os.path.join(folder, "Resp_PDF")
    os.makedirs(pdf_dir, exist_ok=True)

    expected_windows = int(TOTAL_SEC / WIN_SEC)

    wb = Workbook()
    sheet = wb.active
    sheet.title = "Resp_blocks"
    set_col_widths(sheet, [16, 16, 14, 16, 16])

    current_row = 1
    ok = 0

    for fpath in files:
        base = os.path.splitext(os.path.basename(fpath))[0]
        try:
            t, x, fs = load_data(fpath, fs_default=FS_DEFAULT)

            t30, x_raw, x_filt, peaks, rr, abs_change, pct_change, ws, we, baseline = compute_rr_first30s_5s_strict(t, x, fs)

            def padN(arr):
                arr = np.asarray(arr, float)
                out = np.full(expected_windows, np.nan, float)
                out[:min(expected_windows, arr.size)] = arr[:expected_windows]
                return out

            rrN = padN(rr)
            absN = padN(abs_change)
            pctN = padN(pct_change)

            rows_table = []
            for i in range(expected_windows):
                rows_table.append([float(i * WIN_SEC), float((i + 1) * WIN_SEC), rrN[i], absN[i], pctN[i]])

            current_row = write_file_block(sheet, current_row, base, rows_table)

            pdf_path = os.path.join(pdf_dir, base + "_Resp_first30s_5s.pdf")
            save_plot_pdf(pdf_path, t30, x_raw, peaks, rr, pct_change, ws, we)

            ok += 1
            print(f"[OK] {base}")

        except Exception as e:
            sheet.merge_cells(start_row=current_row, start_column=1, end_row=current_row, end_column=5)
            c = sheet.cell(row=current_row, column=1, value=f"{base}  [FAILED]  {e}")
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="F8D7DA")
            c.alignment = Alignment(horizontal="left", vertical="center")
            current_row += 2
            print(f"[FAIL] {base} -> {e}")

    wb.save(out_excel)
    print(f"\nDone. Processed {ok}/{len(files)} files.")
    print(f"Excel: {out_excel}")
    print(f"PDFs : {pdf_dir}")

if __name__ == "__main__":
    main()