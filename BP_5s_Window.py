#!/usr/bin/env python3
# BP_batch_folder_pretty_excel_and_pdf.py
# Batch-process MBP files in a folder:
# - crop to first 30 s
# - compute mean MBP every 5 s (6 windows if >=30s)
# - compute absolute change vs baseline (0-10s) and percent change
# - produce one "pretty" Excel with one block per file (clean table only)
# - produce one PDF per file with 3-row plot
#
# Usage:
#   python BP_batch_folder_pretty_excel_and_pdf.py

import os
import sys
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat

from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter


# ---------------- Remember last-used folder ----------------
# Config file lives next to this script (works fine even if you move the
# whole folder around; if you move just the .py file elsewhere, it'll just
# start a fresh "last folder" memory).
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".bp_batch_config.json")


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


# ---------------- Folder picker (robust) ----------------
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
            title="Select folder containing BP/MBP files",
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


# ---------------- Data loader ----------------
def load_data(path, fs_default=1000.0):
    """
    Load MBP data.
    - CSV/TXT: 1 col -> MBP; 2 cols -> time, MBP
    - MAT: tries common names; otherwise uses longest 1D vector
    Returns: t (s), mbp (mmHg), fs (Hz)
    """
    ext = os.path.splitext(path)[1].lower()
    t = None
    mbp = None
    fs = fs_default

    if ext in [".csv", ".txt"]:
        df = pd.read_csv(path, header=None)
        if df.shape[1] == 1:
            mbp = df.iloc[:, 0].to_numpy(float)
        else:
            t = df.iloc[:, 0].to_numpy(float)
            mbp = df.iloc[:, 1].to_numpy(float)

    elif ext == ".mat":
        S = loadmat(path)
        keys = [k for k in S.keys() if not k.startswith("__")]

        for k in ["mbp", "MBP", "bp", "BP", "mean_bp", "MeanBP", "pressure", "Pressure", "data", "signal", "x"]:
            if k in S:
                v = np.asarray(S[k]).squeeze()
                if v.ndim == 1:
                    mbp = v.astype(float)
                    break

        if mbp is None:
            best = None
            best_len = 0
            for k in keys:
                v = np.asarray(S[k]).squeeze()
                if v.ndim == 1 and v.size > best_len:
                    best = v
                    best_len = v.size
            if best is not None:
                mbp = best.astype(float)

        for k in ["t", "time"]:
            if k in S and mbp is not None:
                v = np.asarray(S[k]).squeeze()
                if v.ndim == 1 and v.size == mbp.size:
                    t = v.astype(float)
                    break
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    if mbp is None:
        raise ValueError("Could not find MBP vector in file.")

    if t is None:
        fs = fs_default
        t = np.arange(mbp.size) / fs
    else:
        dt = np.diff(t)
        dt = dt[np.isfinite(dt)]
        fs = 1.0 / np.median(dt) if dt.size else fs_default

    return t, mbp, fs


# ---------------- Compute MBP per 5 s in first 30 s ----------------
def compute_mbp_first30s_5s(t, mbp, fs, total_sec=30.0, win_sec=5.0):
    """
    Compute mean MBP in each 5 s window for the first 30 s.
    Uses only full 5-s windows (so first 30 s => 6 windows if data >=30 s).
    """
    n_use = int(min(len(mbp), round(total_sec * fs)))
    t = t[:n_use]
    mbp = mbp[:n_use]

    win_samp = int(round(win_sec * fs))
    n_full = n_use // win_samp  # full 5-s windows only

    mbp_win = np.full(n_full, np.nan, float)
    ws = np.full(n_full, np.nan, float)
    we = np.full(n_full, np.nan, float)

    for k in range(n_full):
        s = k * win_samp
        e = (k + 1) * win_samp
        mbp_win[k] = float(np.mean(mbp[s:e]))
        ws[k] = float(t[s])
        we[k] = float(t[e - 1] + 1.0 / fs)

    # baseline: mean of first 10 s (first two windows) if possible; else mean of available windows
    if n_full >= 2:
        baseline = float(np.nanmean(mbp_win[:2]))
    else:
        baseline = float(np.nanmean(mbp_win)) if n_full > 0 else np.nan

    abs_change = mbp_win - baseline
    pct_change = np.full_like(mbp_win, np.nan) if (not np.isfinite(baseline) or baseline == 0) else (abs_change / baseline) * 100.0

    return t, mbp, mbp_win, abs_change, pct_change, ws, we, baseline


# ---------------- Plot and save PDF ----------------
def save_plot_pdf(pdf_path, t, mbp_raw, mbp_win, abs_change, pct_change, ws, we, baseline):
    fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)

    ax[0].plot(t, mbp_raw, linewidth=1)
    ax[0].set_ylabel("MBP (mmHg)")
    ax[0].set_title("MBP (first 30 s)")
    ax[0].grid(True)

    if len(mbp_win) > 0:
        x_step = np.r_[ws, we[-1]]
        ax[1].step(x_step, np.r_[mbp_win, mbp_win[-1]], where="post", linewidth=2)
        ax[1].axhline(baseline, linestyle="--", linewidth=1)
    ax[1].set_ylabel("MBP (mmHg)")
    ax[1].set_title("Mean MBP (5 s windows) and baseline (dashed)")
    ax[1].grid(True)

    if len(pct_change) > 0:
        x_step = np.r_[ws, we[-1]]
        ax[2].step(x_step, np.r_[pct_change, pct_change[-1]], where="post", linewidth=2)
    ax[2].axhline(0, linestyle="--", linewidth=1)
    ax[2].set_ylabel("Change (%)")
    ax[2].set_xlabel("Time (s)")
    ax[2].set_title("Percent change vs baseline (0-10 s)")
    ax[2].grid(True)

    plt.tight_layout()
    fig.savefig(pdf_path)
    plt.close(fig)


# ---------------- Excel helpers ----------------
def set_col_widths(ws, widths):
    for col_idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = w


def apply_border(ws, cell_range):
    thin = Side(style="thin", color="999999")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for row in ws[cell_range]:
        for cell in row:
            cell.border = border


# ---------------- Simplified write_file_block ----------------
def write_file_block(sheet, start_row, file_name, rows_table):
    """
    Writes a clean block per file:
      - merged title row (file name)
      - header row
      - data rows
      - one blank row
    """
    header_fill = PatternFill("solid", fgColor="E9EFF7")
    title_fill = PatternFill("solid", fgColor="DCE6F1")
    bold = Font(bold=True)
    center = Alignment(horizontal="center", vertical="center")
    left = Alignment(horizontal="left", vertical="center")

    r = start_row

    # Title row (merged)
    sheet.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5)
    c = sheet.cell(row=r, column=1, value=file_name)
    c.font = Font(bold=True, size=12)
    c.fill = title_fill
    c.alignment = left
    r += 1

    # Table header
    headers = ["Window_start_s", "Window_end_s", "MBP_mmHg", "AbsChange_mmHg", "PercentChange"]
    for j, h in enumerate(headers, start=1):
        cell = sheet.cell(row=r, column=j, value=h)
        cell.font = bold
        cell.fill = header_fill
        cell.alignment = center
    r += 1

    # Table rows
    for rowvals in rows_table:
        for j, v in enumerate(rowvals, start=1):
            cell = sheet.cell(row=r, column=j, value=v)
            cell.alignment = center
            cell.number_format = "0.000"
        r += 1

    # border around table
    table_top = start_row + 1
    table_bottom = r - 1
    apply_border(sheet, f"A{table_top}:E{table_bottom}")

    r += 1  # blank row between files
    return r


# ---------------- Main batch routine ----------------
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

    if not files:
        print("No .csv/.txt/.mat files found in the selected folder.")
        return

    out_excel = os.path.join(folder, "BP_Summary_first30s_5s_pretty.xlsx")
    pdf_dir = os.path.join(folder, "BP_PDF")
    os.makedirs(pdf_dir, exist_ok=True)

    expected_windows = 6  # 30 s / 5 s
    files = sorted(files)

    # Create workbook
    wb = Workbook()
    sheet = wb.active
    sheet.title = "BP_blocks"

    # Nice column widths (table uses A..E)
    set_col_widths(sheet, [16, 16, 14, 16, 16, 14, 14, 14, 14, 40])

    current_row = 1
    ok = 0

    for fpath in files:
        base = os.path.splitext(os.path.basename(fpath))[0]
        try:
            t, mbp, fs = load_data(fpath, fs_default=1000.0)
            t30, mbp_raw, mbp_win, abs_change, pct_change, ws, we, baseline = compute_mbp_first30s_5s(
                t, mbp, fs, total_sec=30.0, win_sec=5.0
            )

            # ensure 6 values (pad with NaN if <30s)
            def pad6(arr):
                arr = np.asarray(arr, float)
                out = np.full(expected_windows, np.nan, float)
                out[:min(expected_windows, arr.size)] = arr[:expected_windows]
                return out

            mbp6 = pad6(mbp_win)
            abs6 = pad6(abs_change)
            pct6 = pad6(pct_change)

            # build table rows
            rows_table = []
            for i in range(expected_windows):
                rows_table.append([float(i * 5), float((i + 1) * 5), mbp6[i], abs6[i], pct6[i]])

            # write block into Excel
            title = f"{base}"
            current_row = write_file_block(
                sheet,
                current_row,
                title,
                rows_table
            )

            # Save per-file PDF
            pdf_path = os.path.join(pdf_dir, base + "_MBP_first30s_5s.pdf")
            save_plot_pdf(pdf_path, t30, mbp_raw, mbp_win, abs_change, pct_change, ws, we, baseline)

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
    print(f"\nDone. Successfully processed {ok}/{len(files)} files.")
    print(f"Excel saved: {out_excel}")
    print(f"PDF folder : {pdf_dir}")


if __name__ == "__main__":
    main()