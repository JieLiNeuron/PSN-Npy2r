#!/usr/bin/env python3
"""
ECG_batch_adaptive_snapped_pretty.py

Batch-process ECG files in a folder:
 - analyze first 30 s
 - adaptive R-peak detection (energy & polarity candidates + per-window fallback)
 - per-peak amplitude and slope checks to reduce false positives
 - snap detected peaks to nearest raw extrema for neat plotting
 - compute HR (bpm) per 5 s window (only full windows)
 - baseline = mean of first 2 windows (0-10 s)
 - output one pretty Excel (one block per file) and one PDF per file (3-row plot)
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

# ---------------- Parameters (tweak if needed) ----------------
FS_DEFAULT = 1000.0    # default sampling rate if file lacks time vector
TOTAL_SEC = 30.0
WIN_SEC = 5.0

# Filter for ECG (mouse): keep QRS energy
FILT_LOW = 5.0
FILT_HIGH = 150.0
FILT_ORDER = 2

# Detection params (recommended starting values)
MIN_RR_S = 0.05       # allow down to 0.05 s; typical mouse ~0.06-0.12 s
HEIGHT_Z = 3.5        # robust-z threshold (energy/polarity)
PROM_Z = 1.6          # prominence threshold

# Per-window fallback tuning
FALLBACK_P2P_FRAC = 0.5   # if seg p2p >= 0.5 * median_p2p, permit fallback

# Per-peak checks (amplitude + slope)
AMP_THRESH_FULLRANGE_FRAC = 0.08   # amp >= 0.08 * full_range
AMP_THRESH_MEDIANP2P_FRAC = 0.20   # amp >= 0.2 * median_p2p (combined with full_range)
SLOPE_SCALE_FACTOR = 0.06          # factor to compute slope threshold from median_p2p/ window

# Snap parameters
SNAP_SEARCH_MS = 8.0  # +/- ms window to snap detected index to raw extremum

# ---------------- Remember last-used folder ----------------
# Config file lives next to this script (works fine even if you move the
# whole folder around; if you move just the .py file elsewhere, it'll just
# start a fresh "last folder" memory).
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ecg_batch_config.json")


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


# ---------------- Utilities ----------------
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
            title="Select folder containing ECG files",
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


def load_data(path, fs_default=FS_DEFAULT):
    """
    Load data from CSV/TXT (1 column = signal, 2 columns = t,signal)
    or MAT files (try common variable names; else pick longest 1D vector).
    Return: t (s), signal (1D numpy), fs (Hz)
    """
    ext = os.path.splitext(path)[1].lower()
    t = None; sig = None; fs = fs_default

    if ext in [".csv", ".txt"]:
        df = pd.read_csv(path, header=None)
        if df.shape[1] == 1:
            sig = df.iloc[:,0].to_numpy(float)
        else:
            t = df.iloc[:,0].to_numpy(float)
            sig = df.iloc[:,1].to_numpy(float)

    elif ext == ".mat":
        S = loadmat(path)
        keys = [k for k in S.keys() if not k.startswith("__")]
        # try common names
        for k in ["ecg","ECG","ekg","EKG","signal","data","x"]:
            if k in S:
                v = np.asarray(S[k]).squeeze()
                if v.ndim == 1:
                    sig = v.astype(float); break
        # fallback longest 1D
        if sig is None:
            best=None; best_len=0
            for k in keys:
                v = np.asarray(S[k]).squeeze()
                if v.ndim==1 and v.size>best_len:
                    best=v; best_len=v.size
            if best is not None:
                sig = best.astype(float)
        # optional time vector
        for k in ["t","time"]:
            if k in S and sig is not None:
                v=np.asarray(S[k]).squeeze()
                if v.ndim==1 and v.size==sig.size:
                    t=v.astype(float); break
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    if sig is None:
        raise ValueError("Could not find ECG vector in file.")

    if t is None:
        fs = fs_default
        t = np.arange(sig.size)/fs
    else:
        dt = np.diff(t); dt = dt[np.isfinite(dt)]
        if dt.size>0: fs = 1.0/np.median(dt)

    return t, sig, fs

def bandpass(x, fs, low_hz=FILT_LOW, high_hz=FILT_HIGH, order=FILT_ORDER):
    x = np.asarray(x, dtype=float)
    nyq = 0.5 * fs
    low = max(low_hz/nyq, 1e-9)
    high = min(high_hz/nyq, 0.999999)
    if not (0 < low < high < 1): return x
    b,a = butter(order, [low,high], btype="bandpass")
    return filtfilt(b,a,x)

def robust_z(x):
    x = np.asarray(x, dtype=float)
    med = np.median(x)
    mad = np.median(np.abs(x-med))
    scale = 1.4826 * mad
    if scale <= 1e-12:
        return np.zeros_like(x)
    return (x - med) / scale

def snap_peaks_to_raw(peaks, x_raw, fs, search_ms=SNAP_SEARCH_MS):
    """
    Snap each detected index to nearest local extremum (max or min) in raw signal
    within +/- search_ms. Returns sorted unique snapped indices.
    """
    if peaks is None or len(peaks) == 0:
        return np.array([], dtype=int)
    x_raw = np.asarray(x_raw, dtype=float)
    n = x_raw.size
    half = int(round((search_ms / 1000.0) * fs))
    half = max(1, half)
    snapped = np.empty(len(peaks), dtype=int)
    for i,p in enumerate(peaks):
        lo = max(0, p-half); hi = min(n-1, p+half)
        seg = x_raw[lo:hi+1]
        idx_max = int(np.argmax(seg)); idx_min = int(np.argmin(seg))
        val_max = seg[idx_max]; val_min = seg[idx_min]
        snapped[i] = lo + (idx_max if abs(val_max) >= abs(val_min) else idx_min)
    snapped = np.array(sorted(set(snapped.tolist())), dtype=int)
    return snapped

# ---------------- Adaptive HR detection with amp+slope checks ----------------
def compute_hr_first30s_5s_adaptive(
    t, ecg, fs,
    total_sec=TOTAL_SEC, win_sec=WIN_SEC,
    min_rr_s=MIN_RR_S, height_z=HEIGHT_Z, prom_z=PROM_Z,
    filt_low=FILT_LOW, filt_high=FILT_HIGH
):
    """
    Adaptive HR detection with amplitude + slope checks.
    Returns same signature as other functions:
    t_crop, x_raw, x_filt, peaks, hr, abs_change, pct_change, ws, we, baseline
    """
    n_use = int(min(len(ecg), round(total_sec * fs)))
    t = t[:n_use]
    x_raw = ecg[:n_use].astype(float)
    if x_raw.size == 0:
        return t, x_raw, x_raw, np.array([], dtype=int), np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float), np.nan

    x_filt = bandpass(x_raw, fs, low_hz=filt_low, high_hz=filt_high, order=FILT_ORDER)

    # energy & polarity candidates
    z_energy = robust_z(np.abs(x_filt))
    base_dist = max(1, int(round(min_rr_s * fs)))
    try:
        pk_e, prop_e = find_peaks(z_energy, distance=base_dist, height=height_z, prominence=prom_z)
    except Exception:
        pk_e = np.array([], dtype=int); prop_e = {}
    z_pos = robust_z(x_filt); z_neg = robust_z(-x_filt)
    try:
        pk_pos, prop_pos = find_peaks(z_pos, distance=base_dist, height=height_z, prominence=prom_z)
    except Exception:
        pk_pos = np.array([], dtype=int); prop_pos = {}
    try:
        pk_neg, prop_neg = find_peaks(z_neg, distance=base_dist, height=height_z, prominence=prom_z)
    except Exception:
        pk_neg = np.array([], dtype=int); prop_neg = {}

    # choose best candidate set
    def score_set(pk, props):
        if isinstance(props, dict) and "peak_heights" in props and len(props["peak_heights"])>0:
            return np.median(props["peak_heights"])
        else:
            return len(pk)
    scores = {"energy": score_set(pk_e, prop_e), "pos": score_set(pk_pos, prop_pos), "neg": score_set(pk_neg, prop_neg)}
    best_key = max(scores, key=scores.get)
    if best_key == "energy":
        peaks = np.asarray(pk_e, dtype=int)
    elif best_key == "pos":
        peaks = np.asarray(pk_pos, dtype=int)
    else:
        peaks = np.asarray(pk_neg, dtype=int)

    # per-window p2p for fallback and amplitude cues
    win_samp = int(round(win_sec * fs))
    n_full = n_use // win_samp
    p2p_list = []
    for k in range(n_full):
        s = k*win_samp; e = (k+1)*win_samp
        seg = x_filt[s:e]
        if seg.size >= 3:
            segd = seg - np.linspace(seg[0], seg[-1], seg.size)
            p2p_list.append(np.ptp(segd))
        else:
            p2p_list.append(0.0)
    p2p_arr = np.array(p2p_list)
    median_p2p = np.median(p2p_arr[p2p_arr>0]) if np.any(p2p_arr>0) else 0.0
    full_range = np.ptp(x_filt) if x_filt.size>0 else 0.0

    # per-peak absolute amplitude threshold (combined)
    amp_thresh = max(AMP_THRESH_FULLRANGE_FRAC * full_range, AMP_THRESH_MEDIANP2P_FRAC * median_p2p)

    # slope threshold (approx derivative per second)
    slope_thresh = max((median_p2p * fs / (win_samp if win_samp>0 else 1)) * SLOPE_SCALE_FACTOR, 0.01)

    # helper to check a peak by local amp + slope
    def peak_passes_checks(idx):
        if idx < 0 or idx >= len(x_filt):
            return False
        # local baseline median on small window (~10 ms)
        L = int(round(0.01*fs))
        lo = max(0, idx-L); hi = min(len(x_filt)-1, idx+L)
        local = x_filt[lo:hi+1]
        if local.size == 0:
            return False
        local_baseline = np.median(local)
        amp = abs(x_filt[idx] - local_baseline)
        if amp < amp_thresh:
            return False
        # local slope check (max abs diff in small window ~8 ms)
        S = int(round(0.008*fs))
        slo = max(0, idx-S); shi = min(len(x_filt)-1, idx+S)
        seg2 = x_filt[slo:shi+1]
        if seg2.size < 2:
            return False
        max_slope = np.max(np.abs(np.diff(seg2))) * fs  # approx derivative per second
        if max_slope < slope_thresh:
            return False
        return True

    # filter initial peaks by amp+slope
    peaks_filtered = []
    for p in peaks:
        if peak_passes_checks(p):
            peaks_filtered.append(int(p))
    peaks = np.array(sorted(set(peaks_filtered)), dtype=int)

    # per-window counting + fallback
    hr = np.full(n_full, np.nan, float)
    ws = np.full(n_full, np.nan, float)
    we = np.full(n_full, np.nan, float)

    for k in range(n_full):
        s = k*win_samp; e = (k+1)*win_samp
        ws[k] = t[s]; we[k] = t[e-1] + 1.0/fs
        if peaks.size == 0:
            nbeats = 0
        else:
            nbeats = int(np.sum((peaks >= s) & (peaks < e)))
        hr[k] = (nbeats / win_sec) * 60.0

        # fallback if zero beats but window amplitude suggests beats exist
        seg_p2p = float(p2p_arr[k]) if k < len(p2p_arr) else 0.0
        if nbeats == 0 and seg_p2p>0 and median_p2p>0 and (seg_p2p >= FALLBACK_P2P_FRAC * median_p2p):
            relaxed_height = max(1.2, height_z * 0.6)
            relaxed_prom = max(0.8, prom_z * 0.6)
            relaxed_dist = max(1, int(round(base_dist * 0.8)))
            seg = x_filt[s:e]
            z_seg = robust_z(np.abs(seg))
            try:
                local_pk, _ = find_peaks(z_seg, distance=relaxed_dist, height=relaxed_height, prominence=relaxed_prom)
            except Exception:
                local_pk = np.array([], dtype=int)
            local_pk_global = []
            for lp in local_pk:
                gp = lp + s
                if peak_passes_checks(gp):
                    local_pk_global.append(int(gp))
            if len(local_pk_global) > 0:
                peaks = np.array(sorted(set(np.concatenate([peaks, np.array(local_pk_global)]).tolist())), dtype=int)
                nbeats2 = int(np.sum((peaks >= s) & (peaks < e)))
                hr[k] = (nbeats2 / win_sec) * 60.0

    # baseline and output pct
    if n_full >= 2:
        baseline = float(np.nanmean(hr[:2]))
    else:
        baseline = float(np.nanmean(hr)) if n_full > 0 else np.nan
    abs_change = hr - baseline
    pct_change = np.full_like(hr, np.nan)
    if np.isfinite(baseline) and baseline != 0:
        pct_change = (abs_change / baseline) * 100.0

    peaks = np.array(sorted(set(peaks.tolist())), dtype=int)
    return t, x_raw, x_filt, peaks, hr, abs_change, pct_change, ws, we, baseline

# ---------------- Plot / Excel utilities ----------------
def save_plot_pdf(pdf_path, t, x_raw, peaks_for_plot, hr, pct, ws, we):
    fig, ax = plt.subplots(3,1,figsize=(10,7.5), sharex=True)
    ax[0].plot(t, x_raw, linewidth=1)
    if peaks_for_plot.size > 0:
        ax[0].plot(t[peaks_for_plot], x_raw[peaks_for_plot], 'o', markersize=4, color='tab:orange')
    ax[0].set_ylabel('ECG (a.u.)'); ax[0].set_title('ECG (first 30 s) with detected peaks (snapped)'); ax[0].grid(True)
    if len(hr) > 0:
        x_step = np.r_[ws, we[-1]]; ax[1].step(x_step, np.r_[hr, hr[-1]], where='post', linewidth=2)
    ax[1].set_ylabel('HR (bpm)'); ax[1].set_title('Heart rate (5 s windows)'); ax[1].grid(True)
    if len(pct) > 0:
        x_step = np.r_[ws, we[-1]]; ax[2].step(x_step, np.r_[pct, pct[-1]], where='post', linewidth=2)
    ax[2].axhline(0, linestyle='--'); ax[2].set_ylabel('Change (%)'); ax[2].set_xlabel('Time (s)'); ax[2].set_title('Percent change vs baseline'); ax[2].grid(True)
    plt.tight_layout(); fig.savefig(pdf_path); plt.close(fig)

def set_col_widths(ws, widths):
    for col_idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = w

def apply_border(ws, cell_range):
    thin = Side(style='thin', color='999999'); border = Border(left=thin,right=thin,top=thin,bottom=thin)
    for row in ws[cell_range]:
        for cell in row:
            cell.border = border

def write_file_block(sheet, start_row, file_name, rows_table):
    header_fill = PatternFill('solid', fgColor='E9EFF7'); title_fill = PatternFill('solid', fgColor='DCE6F1')
    bold = Font(bold=True); center = Alignment(horizontal='center', vertical='center'); left = Alignment(horizontal='left', vertical='center')
    r = start_row
    sheet.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5)
    c = sheet.cell(row=r, column=1, value=file_name); c.font = Font(bold=True, size=12); c.fill = title_fill; c.alignment = left
    r += 1
    headers = ["Window_start_s","Window_end_s","HR_bpm","AbsChange_bpm","PercentChange"]
    for j,h in enumerate(headers, start=1):
        cell = sheet.cell(row=r, column=j, value=h); cell.font = bold; cell.fill = header_fill; cell.alignment = center
    r += 1
    for rowvals in rows_table:
        for j,v in enumerate(rowvals, start=1):
            cell = sheet.cell(row=r, column=j, value=v); cell.alignment = center; cell.number_format = "0.000"
        r += 1
    table_top = start_row+1; table_bottom = r-1
    apply_border(sheet, f"A{table_top}:E{table_bottom}")
    r += 1
    return r

# ---------------- Main batch routine ----------------
def main():
    folder = pick_folder()
    if not folder:
        print("已取消。"); return
    if not os.path.isdir(folder):
        print(f"[错误] 这不是一个有效的文件夹路径: {folder}"); return

    patterns = ["*.csv","*.txt","*.mat"]; files=[]
    for p in patterns: files.extend(glob.glob(os.path.join(folder,p)))
    if not files:
        print("No .csv/.txt/.mat files found."); return

    out_excel = os.path.join(folder, "ECG_Summary_first30s_5s_adaptive_pretty.xlsx")
    pdf_dir = os.path.join(folder, "ECG_PDF"); os.makedirs(pdf_dir, exist_ok=True)

    expected_windows = int(TOTAL_SEC / WIN_SEC)
    files = sorted(files)

    wb = Workbook(); sheet = wb.active; sheet.title = "ECG_blocks"; set_col_widths(sheet, [16,16,14,16,16])

    current_row = 1; ok = 0
    for fpath in files:
        base = os.path.splitext(os.path.basename(fpath))[0]
        try:
            t, ecg, fs = load_data(fpath, fs_default=FS_DEFAULT)
            t30, x_raw, x_filt, peaks, hr, abs_change, pct_change, ws, we, baseline = compute_hr_first30s_5s_adaptive(
                t, ecg, fs,
                total_sec=TOTAL_SEC, win_sec=WIN_SEC,
                min_rr_s=MIN_RR_S, height_z=HEIGHT_Z, prom_z=PROM_Z,
                filt_low=FILT_LOW, filt_high=FILT_HIGH
            )

            # snapped peaks for plotting
            peaks_snap = snap_peaks_to_raw(peaks, x_raw, fs, search_ms=SNAP_SEARCH_MS)

            def pad6(arr):
                arr = np.asarray(arr, float); out = np.full(expected_windows, np.nan, float); out[:min(expected_windows, arr.size)] = arr[:expected_windows]; return out

            hr6 = pad6(hr); abs6 = pad6(abs_change); pct6 = pad6(pct_change)

            rows_table = []
            for i in range(expected_windows):
                rows_table.append([float(i*WIN_SEC), float((i+1)*WIN_SEC), hr6[i], abs6[i], pct6[i]])

            current_row = write_file_block(sheet, current_row, base, rows_table)

            pdf_path = os.path.join(pdf_dir, base + "_ECG_first30s_5s_adaptive.pdf")
            save_plot_pdf(pdf_path, t30, x_raw, peaks_snap, hr, pct_change, ws, we)

            ok += 1
            print(f"[OK] {base}")

        except Exception as e:
            sheet.merge_cells(start_row=current_row, start_column=1, end_row=current_row, end_column=5)
            c = sheet.cell(row=current_row, column=1, value=f"{base}  [FAILED]  {e}")
            c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="F8D7DA"); c.alignment = Alignment(horizontal='left', vertical='center')
            current_row += 2
            print(f"[FAIL] {base} -> {e}")

    wb.save(out_excel)
    print(f"\nDone. Processed {ok}/{len(files)} files.")
    print(f"Excel: {out_excel}")
    print(f"PDFs : {pdf_dir}")

if __name__ == "__main__":
    main()