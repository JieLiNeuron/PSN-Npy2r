"""
Open-field optogenetics tracking - final version (square 40 x 40 cm arena)

For every video in a chosen folder:
  1. you click the 4 arena corners (any order) and enter the stimulation onset time
  2. all videos are then tracked automatically (background subtraction + erosion
     to suppress the optical fiber / cable)

Windows analysed (relative to stimulation onset):
  pre   : 60 s before stimulation
  stim  : 10 s during stimulation
  post  : 60 s after stimulation ends

For each window: trajectory distance (cm), moving / stationary time, mean speed, bout
(moving-only) speed, number of movement bouts, and time spent in the center zone
(central 20 x 20 cm of the 40 x 40 cm arena).

Each video gets its own output folder (named after the video, created next to it):
  <name>_track.csv        per-sample coordinates (cm), phase, step distance, center flag
  <name>_summary.csv      per-window distance / center time / detection rate
  <name>_trajectory.pdf   ONE page, one figure: pre / stim / post in 3 colors, no clipping masks
  <name>_summary.txt      human-readable summary
A batch_summary.csv (all videos, all windows) is written into the selected folder.
"""

import json
import subprocess
import sys
import tkinter as tk
import traceback
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # file output only; avoids clashing with tkinter / OpenCV windows
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


# ================= USER SETTINGS =================
ARENA_SIZE_CM = 40.0     # square arena: 40 x 40 cm
CENTER_SIZE_CM = 20.0    # center zone: central 20 x 20 cm

PRE_S = 60.0
STIM_S = 10.0
POST_S = 60.0

# Every video is sampled at this rate regardless of its native frame rate,
# so distances are comparable across videos shot at different fps.
ANALYSIS_FPS = 30.0

# Size (px) of the square top-down warped arena image used for tracking.
WARP_SIZE_PX = 600

# ---- Background-subtraction detection settings ----
BACKGROUND_SAMPLE_FRAMES = 150   # frames sampled across the window for the median background
DIFF_THRESH = 35                 # intensity difference from background counted as "mouse"
MIN_MOUSE_AREA = 150             # smallest contour area (px^2, AFTER erosion) accepted as mouse
MAX_MOUSE_AREA = 100000          # largest contour area (px^2) accepted as mouse
OPEN_KERNEL = 5                  # morphological opening (removes small noise)
CLOSE_KERNEL = 9                 # morphological closing (fills small holes)
ERODE_KERNEL = 9                 # erosion kernel: thin fiber/cable disappears, body stays
SEARCH_RADIUS_PX = 120           # how far (px) the mouse can move between sampled frames
MAX_JUMP_PX = 80                 # a jump larger than this is rejected as a bad detection
REACQUIRE_AFTER_MISSES = 15      # after this many consecutive misses, forget the last position
MAX_GAP_FILL = 10                # only gaps of <= this many samples are interpolated

# ---- Movement / speed settings ----
# Speed is computed from displacement over MOVE_SMOOTH_S (not step-by-step), which cancels
# small tracking jitter so a motionless mouse reads ~0 cm/s.
MOVE_SPEED_THRESH_CM_S = 2.0   # smoothed speed >= this counts as moving
MOVE_SMOOTH_S = 0.3            # window (s) over which displacement / time gives the speed
MIN_PAUSE_S = 0.5              # stationary pauses shorter than this inside a movement count as moving
MIN_BOUT_S = 0.5               # movements shorter than this count as stationary

# ---- Trajectory PDF (single page, one figure, made for editing in Illustrator) ----
PHASE_COLORS = {"pre": "#1f77b4", "stim": "#d62728", "post": "#2ca02c"}   # blue / red / green
PLOT_LINEWIDTH = 1.0
PLOT_SHOW_CENTER_BOX = True      # dashed outline of the center zone

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".m4v",
    ".mpg", ".mpeg", ".webm", ".asf", ".ts", ".mts", ".m2ts", ".3gp",
}

CONFIG_FILE = Path.home() / ".open_field_tracker_config.json"
# ================================================

# Derived constants
CM_PER_PX = ARENA_SIZE_CM / (WARP_SIZE_PX - 1)   # corners map to pixel 0 and WARP_SIZE_PX-1
CENTER_LO = (ARENA_SIZE_CM - CENTER_SIZE_CM) / 2.0
CENTER_HI = CENTER_LO + CENTER_SIZE_CM
WINDOW_NAMES = ["pre", "stim", "post"]
WINDOW_LABELS = {"pre": "Pre-stimulation", "stim": "Stimulation", "post": "Post-stimulation"}


# ============================================================
# Remembered folder
# ============================================================
def load_last_folder():
    """Return the last folder the user picked, if it still exists on disk."""
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r") as f:
                data = json.load(f)
            last = data.get("last_folder", "")
            if last and Path(last).is_dir():
                return last
        except (json.JSONDecodeError, OSError):
            pass
    return ""


def save_last_folder(folder_path):
    """Remember the folder the user just picked for next time."""
    try:
        with open(CONFIG_FILE, "w") as f:
            json.dump({"last_folder": str(folder_path)}, f)
    except OSError:
        pass


# ============================================================
# Folder selection dialog (centered on the monitor the mouse is on)
# ============================================================
def _get_active_monitor_rect(root):
    """
    Return (left, top, right, bottom) of the monitor containing the mouse
    cursor, or None if it cannot be determined (caller then centers on the
    whole screen).
    """
    # Windows
    try:
        import ctypes
        from ctypes import wintypes

        if hasattr(ctypes, "windll"):
            user32 = ctypes.windll.user32
            pt = wintypes.POINT()
            user32.GetCursorPos(ctypes.byref(pt))

            class MONITORINFO(ctypes.Structure):
                _fields_ = [
                    ("cbSize", wintypes.DWORD),
                    ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT),
                    ("dwFlags", wintypes.DWORD),
                ]

            MONITOR_DEFAULTTONEAREST = 2
            hmonitor = user32.MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST)
            info = MONITORINFO()
            info.cbSize = ctypes.sizeof(MONITORINFO)
            if user32.GetMonitorInfoW(hmonitor, ctypes.byref(info)):
                r = info.rcMonitor
                return (r.left, r.top, r.right, r.bottom)
    except Exception:
        pass

    # macOS (CoreGraphics, no extra packages needed)
    try:
        if sys.platform == "darwin":
            import ctypes
            import ctypes.util

            lib_path = ctypes.util.find_library("CoreGraphics")
            if lib_path:
                cg = ctypes.CDLL(lib_path)

                class CGPoint(ctypes.Structure):
                    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

                class CGSize(ctypes.Structure):
                    _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]

                class CGRect(ctypes.Structure):
                    _fields_ = [("origin", CGPoint), ("size", CGSize)]

                cg.CGDisplayBounds.restype = CGRect
                cg.CGDisplayBounds.argtypes = [ctypes.c_uint32]
                cg.CGEventCreate.restype = ctypes.c_void_p
                cg.CGEventCreate.argtypes = [ctypes.c_void_p]
                cg.CGEventGetLocation.restype = CGPoint
                cg.CGEventGetLocation.argtypes = [ctypes.c_void_p]

                event = cg.CGEventCreate(None)
                loc = cg.CGEventGetLocation(event)
                px, py = loc.x, loc.y

                max_displays = 16
                display_ids = (ctypes.c_uint32 * max_displays)()
                display_count = ctypes.c_uint32(0)
                err = cg.CGGetActiveDisplayList(max_displays, display_ids, ctypes.byref(display_count))

                if err == 0:
                    for i in range(display_count.value):
                        rect = cg.CGDisplayBounds(display_ids[i])
                        left = rect.origin.x
                        top = rect.origin.y
                        right = left + rect.size.width
                        bottom = top + rect.size.height
                        if left <= px < right and top <= py < bottom:
                            return (left, top, right, bottom)
    except Exception:
        pass

    # Other platforms: optional "screeninfo" package
    try:
        import screeninfo

        px = root.winfo_pointerx()
        py = root.winfo_pointery()
        for m in screeninfo.get_monitors():
            if m.x <= px < m.x + m.width and m.y <= py < m.y + m.height:
                return (m.x, m.y, m.x + m.width, m.y + m.height)
    except Exception:
        pass

    return None


def choose_folder_dialog():
    """
    Native OS folder picker, positioned via a tiny invisible parent window
    centered on the monitor the mouse cursor is on. Falls back to the native
    macOS picker if Tkinter's dialog is unavailable.
    """
    last_folder = load_last_folder()
    start_dir = last_folder if last_folder else str(Path.home())

    tkinter_error = None
    try:
        from tkinter import filedialog

        root = tk.Tk()

        window_w, window_h = 1, 1
        monitor_rect = _get_active_monitor_rect(root)
        if monitor_rect is not None:
            m_left, m_top, m_right, m_bottom = monitor_rect
            pos_x = int(m_left + (m_right - m_left - window_w) // 2)
            pos_y = int(m_top + (m_bottom - m_top - window_h) // 2)
        else:
            root.update_idletasks()
            pos_x = (root.winfo_screenwidth() // 2) - (window_w // 2)
            pos_y = (root.winfo_screenheight() // 2) - (window_h // 2)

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

        folder_selected = filedialog.askdirectory(
            parent=root,
            title="Select the folder containing the videos",
            initialdir=start_dir,
        )

        try:
            root.destroy()
        except Exception:
            pass

        if folder_selected:
            save_last_folder(folder_selected)
            return Path(folder_selected)

    except Exception as exc:
        tkinter_error = exc

    if sys.platform == "darwin":
        apple_script = (
            'try\n'
            f'set defaultFolder to POSIX file "{start_dir}"\n'
            'set selectedFolder to choose folder with prompt "Select the folder containing the videos" default location defaultFolder\n'
            'return POSIX path of selectedFolder\n'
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
            folder_selected = result.stdout.strip()
            if folder_selected:
                save_last_folder(folder_selected)
                return Path(folder_selected)
        except Exception:
            pass

    if tkinter_error is not None:
        print(f"Folder dialog error: {tkinter_error}")

    return None


def list_video_files(folder_path):
    """Return a sorted list of video files in the given folder (not subfolders)."""
    files = [p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
    return sorted(files)


# ============================================================
# Stimulation time input
# ============================================================
def parse_time(t):
    """Parse mm:ss or seconds string to seconds (float)."""
    t = t.strip()
    if ":" in t:
        m, s = t.split(":")
        return int(m) * 60 + float(s)
    return float(t)


def ask_stim_time(video_name, duration_sec):
    """Ask for the stimulation start time of one video; retry on bad input."""
    while True:
        raw = input(f"\nEnter stimulation start time for {video_name} (format mm:ss or seconds): ")
        try:
            t = parse_time(raw)
        except ValueError:
            print("Invalid format, please try again, e.g. 1:30 or 90")
            continue

        if t < 0 or (duration_sec > 0 and t >= duration_sec):
            print(f"Time is outside the video duration ({duration_sec:.1f} s). Please try again.")
            continue
        if t < PRE_S:
            print(f"Warning: only {t:.1f} s available before stimulation (< {PRE_S:.0f} s).")
        if duration_sec > 0 and t + STIM_S + POST_S > duration_sec:
            print(f"Warning: only {max(0.0, duration_sec - t - STIM_S):.1f} s available after stimulation "
                  f"(< {POST_S:.0f} s).")
        return t


# ============================================================
# Arena corner selection (click 4 points, any order)
# ============================================================
_clicked_points = []


def _corner_mouse_callback(event, x, y, flags, param):
    global _clicked_points
    if event == cv2.EVENT_LBUTTONDOWN and len(_clicked_points) < 4:
        _clicked_points.append((x, y))


def select_arena_corners(frame, video_name=""):
    """
    Let the user click the 4 corners of the arena, in any order.
    Returns the 4 clicked points, or None if the user pressed Q to skip.
    """
    global _clicked_points
    _clicked_points = []

    window_name = "Select 4 arena corners"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, _corner_mouse_callback)

    result = None
    while True:
        canvas = frame.copy()

        for i, pt in enumerate(_clicked_points):
            cv2.circle(canvas, pt, 6, (0, 0, 255), -1)
            cv2.putText(canvas, str(i + 1), (pt[0] + 8, pt[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        if len(_clicked_points) == 4:
            pts = np.array(order_corners(_clicked_points), dtype=np.int32)
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

        cv2.putText(canvas, f"Video: {video_name}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 255, 50), 2)
        cv2.putText(canvas, "Click the 4 arena corners, in any order", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 255, 50), 2)
        cv2.putText(canvas, "Press ENTER to confirm, R to reset, Q to skip this video", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 255, 50), 2)

        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r"):
            _clicked_points = []
        elif key == ord("q"):
            result = None
            break
        elif key == 13:  # Enter
            if len(_clicked_points) == 4:
                result = np.array(_clicked_points, dtype=np.float32)
                break

    cv2.destroyWindow(window_name)
    return result


def order_corners(pts):
    """
    Put 4 clicked corners (any click order) into the order TL, TR, BR, BL
    as seen in the video frame. Uses the convex hull to walk around the
    quadrilateral, forces the same winding direction every time (so the
    warped view is never mirrored), and starts from the corner closest to
    the frame's top-left.
    """
    pts = np.array(pts, dtype=np.float32)
    hull = cv2.convexHull(pts).reshape(-1, 2)

    if len(hull) != 4:
        # Clicks did not form a proper convex quadrilateral - fall back to sum/diff ordering.
        print("  Warning: the 4 clicked points do not form a convex quadrilateral; "
              "check the arena outline in the saved trajectory.")
        s = pts.sum(axis=1)
        d = (pts[:, 1] - pts[:, 0])
        return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                         pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)

    # Signed area (image coordinates, y down): positive = TL -> TR -> BR -> BL winding
    x, y = hull[:, 0], hull[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if area2 < 0:
        hull = hull[::-1]

    start = int(np.argmin(hull.sum(axis=1)))
    return np.roll(hull, -start, axis=0).astype(np.float32)


def get_homography(src_pts, warp_size=WARP_SIZE_PX):
    """Perspective transform from the clicked arena corners to a square top-down view."""
    ordered = order_corners(src_pts)
    w = warp_size - 1
    dst_pts = np.array([[0, 0], [w, 0], [w, w], [0, w]], dtype=np.float32)
    return cv2.getPerspectiveTransform(ordered, dst_pts)


def warp_frame(frame, H, warp_size=WARP_SIZE_PX):
    """Warp a frame to the square top-down arena view."""
    return cv2.warpPerspective(frame, H, (warp_size, warp_size))


# ============================================================
# Background-subtraction mouse detection (with fiber erosion)
# ============================================================
def build_background(cap, H, start_frame, end_frame, warp_size=WARP_SIZE_PX,
                     sample_frames=BACKGROUND_SAMPLE_FRAMES):
    """
    Per-pixel median of frames sampled across the whole analysis window.
    The mouse is in the arena the whole time, but as long as it does not sit
    in the same spot for most of the window, the median is the empty floor.
    """
    end_frame = max(start_frame + 1, end_frame)
    n = min(sample_frames, end_frame - start_frame)
    indices = np.linspace(start_frame, end_frame - 1, n, dtype=int)

    gray_frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        warped = warp_frame(frame, H, warp_size)
        gray_frames.append(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))

    if len(gray_frames) == 0:
        raise RuntimeError("Failed to build background for this video.")

    return np.median(np.stack(gray_frames, axis=0), axis=0).astype(np.uint8)


def find_mouse_mask(gray, bg):
    """Foreground mask: background subtraction, morphological cleanup, then
    erosion to remove thin optical fiber / cable structures."""
    diff = cv2.absdiff(gray, bg)
    _, mask = cv2.threshold(diff, DIFF_THRESH, 255, cv2.THRESH_BINARY)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KERNEL, CLOSE_KERNEL))
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ERODE_KERNEL, ERODE_KERNEL))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.erode(mask, k_erode, iterations=1)
    return mask


def contour_centroid(cnt):
    M = cv2.moments(cnt)
    if M["m00"] == 0:
        return None
    return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]], dtype=np.float32)


def choose_best_contour(contours, prev_xy=None):
    """Choose the contour most likely to be the mouse body."""
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_MOUSE_AREA or area > MAX_MOUSE_AREA:
            continue
        c = contour_centroid(cnt)
        if c is None:
            continue
        candidates.append((cnt, area, c))

    if not candidates:
        return None

    if prev_xy is None:
        return max(candidates, key=lambda item: item[1])[0]

    scored = []
    for cnt, area, c in candidates:
        dist = np.linalg.norm(c - prev_xy)
        if dist <= SEARCH_RADIUS_PX:
            scored.append((dist - 0.002 * area, cnt))

    if scored:
        return min(scored, key=lambda item: item[0])[1]

    return max(candidates, key=lambda item: item[1])[0]


def detect_mouse(gray, bg, prev_xy=None):
    """Return the mouse centroid (warped px) or None if nothing suitable was found."""
    mask = find_mouse_mask(gray, bg)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = choose_best_contour(contours, prev_xy=prev_xy)
    if best is None:
        return None

    xy = contour_centroid(best)
    if xy is None:
        return None

    if prev_xy is not None and np.linalg.norm(xy - prev_xy) > MAX_JUMP_PX:
        return None

    return xy


# ============================================================
# Data processing helpers
# ============================================================
def assign_phase(t_s, stim_t):
    """Label each time point as pre / stim / post."""
    return np.select([t_s < stim_t, t_s < stim_t + STIM_S], ["pre", "stim"], default="post")


def fill_short_gaps(series, max_gap):
    """
    Linearly interpolate missing values, but only inside gaps of <= max_gap
    consecutive samples (longer gaps stay NaN entirely, instead of being
    partially filled).
    """
    isna = series.isna()
    group = (isna != isna.shift()).cumsum()
    gap_len = isna.groupby(group).transform("sum")
    filled = series.interpolate(limit_area="inside")
    filled[isna & (gap_len > max_gap)] = np.nan
    return filled


def _runs(mask):
    """Return [(start, end_exclusive), ...] for every run of consecutive True values."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or not m.any():
        return []
    padded = np.concatenate(([False], m, [False])).astype(np.int8)
    d = np.diff(padded)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def classify_movement(df, dt):
    """
    Add two columns:
      speed_cm_s : speed from the displacement between the positions h samples before and
                   after each sample, divided by the elapsed time (suppresses jitter)
      moving     : True while the animal is in a movement bout
    A sample is "moving" if speed >= MOVE_SPEED_THRESH_CM_S. Short stationary pauses
    (< MIN_PAUSE_S) between two moving samples are bridged, then movements shorter than
    MIN_BOUT_S are discarded. Samples without a valid speed (tracking gaps) are never moving.
    """
    h = max(1, int(round(MOVE_SMOOTH_S / (2.0 * dt))))
    dx = df["x_cm"].shift(-h) - df["x_cm"].shift(h)
    dy = df["y_cm"].shift(-h) - df["y_cm"].shift(h)
    speed = np.hypot(dx, dy) / (2.0 * h * dt)

    speed_arr = speed.to_numpy(dtype=float)
    valid = ~np.isnan(speed_arr)
    with np.errstate(invalid="ignore"):
        moving = valid & (speed_arr >= MOVE_SPEED_THRESH_CM_S)

    n_pause = int(round(MIN_PAUSE_S / dt))
    n_bout = int(round(MIN_BOUT_S / dt))

    # 1) bridge short stationary pauses that sit between two moving samples
    for s, e in _runs(valid & ~moving):
        if (e - s) < n_pause and s > 0 and e < len(moving) and moving[s - 1] and moving[e]:
            moving[s:e] = True

    # 2) drop movements that are too short
    for s, e in _runs(moving):
        if (e - s) < n_bout:
            moving[s:e] = False

    df["speed_cm_s"] = speed_arr
    df["moving"] = moving
    return df


def compute_window_stats(df, stim_t, dt):
    """Per-window distance, speed, movement, center time and detection statistics."""
    bounds = {
        "pre": (max(0.0, stim_t - PRE_S), stim_t),
        "stim": (stim_t, stim_t + STIM_S),
        "post": (stim_t + STIM_S, stim_t + STIM_S + POST_S),
    }
    # Each movement bout is counted once, in the window that contains its midpoint,
    # and keeps its full duration (so smoothing at a window edge cannot create fake bouts).
    moving_all = df["moving"].to_numpy(dtype=bool)
    phase_all = df["phase"].to_numpy()
    speed_all = df["speed_cm_s"].to_numpy(dtype=float)
    bout_durs_by_phase = {n: [] for n in WINDOW_NAMES}
    bout_speed_sum = {n: 0.0 for n in WINDOW_NAMES}
    bout_speed_n = {n: 0 for n in WINDOW_NAMES}
    for s_, e_ in _runs(moving_all):
        ph = phase_all[(s_ + e_ - 1) // 2]
        bout_durs_by_phase[ph].append((e_ - s_) * dt)
        bout_speed_sum[ph] += float(np.sum(speed_all[s_:e_]))
        bout_speed_n[ph] += (e_ - s_)

    rows = []
    for name in WINDOW_NAMES:
        sub = df[df["phase"] == name]
        sampled = len(sub)
        detected = int(sub["detected"].sum())
        tracked = int(sub["x_cm"].notna().sum())      # detected + short interpolated gaps
        n_center = int(sub["in_center"].sum())

        distance = float(sub["step_cm"].sum())
        n_steps = int(sub["step_cm"].notna().sum())

        n_valid = int(sub["speed_cm_s"].notna().sum())      # samples that could be classified
        n_moving = int(sub["moving"].sum())
        bout_durs = bout_durs_by_phase[name]

        rows.append({
            "window": name,
            "start_s": bounds[name][0],
            "end_s": bounds[name][1],
            "distance_cm": distance,
            "mean_speed_cm_s": (distance / (n_steps * dt)) if n_steps else np.nan,
            "moving_time_s": n_moving * dt,
            "stationary_time_s": (n_valid - n_moving) * dt,
            "moving_pct_of_classified_time": (100.0 * n_moving / n_valid) if n_valid else np.nan,
            "bout_speed_cm_s": (bout_speed_sum[name] / bout_speed_n[name]) if bout_speed_n[name] else np.nan,
            "peak_speed_cm_s": float(sub["speed_cm_s"].max()) if n_valid else np.nan,
            "n_bouts": len(bout_durs),
            "mean_bout_duration_s": float(np.mean(bout_durs)) if bout_durs else np.nan,
            "center_time_s": n_center * dt,
            "center_pct_of_tracked_time": (100.0 * n_center / tracked) if tracked else np.nan,
            "tracked_time_s": tracked * dt,
            "detected_points": detected,
            "sampled_points": sampled,
            "detection_rate_pct": (100.0 * detected / sampled) if sampled else np.nan,
        })
    return pd.DataFrame(rows)


# ============================================================
# Plot (one page, one figure, no clipping masks - for Illustrator)
# ============================================================
def save_trajectory_pdf(df, out_pdf):
    """
    Single-page PDF with one axes:
      - pre / stim / post are three separate lines in different colors (PHASE_COLORS)
      - no title, legend or background fill, so it drops straight into Illustrator
      - nothing is clipped (clip_on=False), so no clipping masks are created
      - text is stored as real TrueType text (pdf.fonttype 42), so it stays editable
    The stim and post lines start at the last sample of the previous phase so the path
    is continuous (drawing only; it does not affect any calculation).
    """
    rc = {"pdf.fonttype": 42, "font.family": "sans-serif", "axes.linewidth": 1.0}
    with plt.rc_context(rc):
        fig_w = 5.0 * min(1.0, ARENA_SIZE_CM / ARENA_SIZE_CM) + 1.3
        fig_h = 5.0 * min(1.0, ARENA_SIZE_CM / ARENA_SIZE_CM) + 1.0
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        fig.patch.set_visible(False)
        ax.patch.set_visible(False)

        for name in WINDOW_NAMES:
            mask = (df["phase"] == name)
            if name != "pre":
                mask = mask | mask.shift(-1, fill_value=False)
            sub = df[mask]
            ax.plot(sub["x_cm"], sub["y_cm"], color=PHASE_COLORS[name],
                    lw=PLOT_LINEWIDTH, clip_on=False)

        if PLOT_SHOW_CENTER_BOX:
            box = Rectangle((CENTER_LO, CENTER_LO), CENTER_SIZE_CM, CENTER_SIZE_CM,
                            fill=False, ec="gray", lw=0.8, ls="--")
            ax.add_patch(box)
            box.set_clip_on(False)

        # axes frame = arena outline
        ax.set_xlim(0, ARENA_SIZE_CM)
        ax.set_ylim(ARENA_SIZE_CM, 0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (cm)")
        ax.set_ylabel("Y (cm)")
        fig.tight_layout()
        fig.savefig(out_pdf)
        plt.close(fig)


# ============================================================
# Phase 1: collect arena corners and stim time
# ============================================================
def collect_video_metadata(video_path):
    """Show the first frame, let the user click the arena corners and enter
    the stimulation time. Returns None if the video was skipped."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  Could not open {video_path.name}, skipping.")
        return None

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / native_fps if native_fps > 0 else 0.0

    ok, first_frame = cap.read()
    cap.release()
    if not ok:
        print(f"  Could not read the first frame of {video_path.name}, skipping.")
        return None
    if native_fps <= 0:
        print(f"  Invalid frame rate in {video_path.name}, skipping.")
        return None

    print("")
    print("=" * 70)
    print(f"Video: {video_path.name}")
    print(f"Full path: {video_path}")
    print(f"Native FPS: {native_fps:.3f} | Duration: {duration_sec:.1f} s")
    print("Please click the 4 arena corners for this video.")

    src_pts = select_arena_corners(first_frame, video_name=video_path.name)
    if src_pts is None:
        print(f"  Skipped {video_path.name} (no arena selected).")
        return None

    H = get_homography(src_pts, warp_size=WARP_SIZE_PX)
    stim_t = ask_stim_time(video_path.name, duration_sec)

    return {
        "video_path": video_path,
        "H": H,
        "native_fps": native_fps,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
        "stim_t": stim_t,
    }


# ============================================================
# Phase 2: automatic processing
# ============================================================
def process_one_video(metadata):
    """Track one video, save its results folder, and return its per-window stats."""
    video_path = metadata["video_path"]
    H = metadata["H"]
    native_fps = metadata["native_fps"]
    total_frames = metadata["total_frames"]
    duration_sec = metadata["duration_sec"]
    stim_t = metadata["stim_t"]

    start_t = max(0.0, stim_t - PRE_S)
    end_t = stim_t + STIM_S + POST_S
    start_frame = int(round(start_t * native_fps))
    end_frame = int(round(end_t * native_fps))
    if total_frames > 0:
        end_frame = min(end_frame, total_frames)
    if end_frame <= start_frame:
        raise RuntimeError("Analysis window is empty (check the stimulation time).")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    print(f"Processing: {video_path.name}")
    print("  Building background...")
    bg = build_background(cap, H, start_frame, end_frame)

    # Seek once, then decode sequentially (seeking per frame can drift on
    # compressed video). Only every frame_step-th frame is tracked, so the
    # trajectory is sampled at ~ANALYSIS_FPS regardless of native fps.
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_step = max(1, int(round(native_fps / ANALYSIS_FPS)))
    dt = frame_step / native_fps   # actual time between tracked samples (s)

    print("  Tracking...")
    records = []
    prev_xy = None
    misses = 0
    frame_idx = start_frame

    while frame_idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break

        if (frame_idx - start_frame) % frame_step == 0:
            warped = warp_frame(frame, H, WARP_SIZE_PX)
            gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
            xy = detect_mouse(gray, bg, prev_xy=prev_xy)

            if xy is not None:
                prev_xy = xy
                misses = 0
                records.append((frame_idx / native_fps, float(xy[0]), float(xy[1])))
            else:
                misses += 1
                if misses > REACQUIRE_AFTER_MISSES:
                    prev_xy = None   # lost for too long: allow re-detection anywhere
                records.append((frame_idx / native_fps, np.nan, np.nan))

        frame_idx += 1

    cap.release()

    if not records:
        raise RuntimeError("No frames were read in the analysis window.")

    df = pd.DataFrame(records, columns=["t_s", "x_px", "y_px"])
    df["detected"] = df["x_px"].notna()
    df["x_cm"] = df["x_px"] * CM_PER_PX
    df["y_cm"] = df["y_px"] * CM_PER_PX
    df = df.drop(columns=["x_px", "y_px"])

    df["x_cm"] = fill_short_gaps(df["x_cm"], MAX_GAP_FILL)
    df["y_cm"] = fill_short_gaps(df["y_cm"], MAX_GAP_FILL)

    df["t_rel_stim_s"] = df["t_s"] - stim_t
    df["phase"] = assign_phase(df["t_s"], stim_t)

    dx = df["x_cm"].diff()
    dy = df["y_cm"].diff()
    df["step_cm"] = np.sqrt(dx * dx + dy * dy)   # NaN if either point is missing -> skipped in sums

    df["in_center"] = (
        df["x_cm"].between(CENTER_LO, CENTER_HI) & df["y_cm"].between(CENTER_LO, CENTER_HI)
    )

    df = classify_movement(df, dt)
    stats = compute_window_stats(df, stim_t, dt)

    # ---------- outputs ----------
    stem = video_path.stem
    out_dir = video_path.parent / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    track_cols = ["t_s", "t_rel_stim_s", "phase", "x_cm", "y_cm", "step_cm", "speed_cm_s",
                  "moving", "in_center", "detected"]
    out_track = df[track_cols].copy()
    out_track["in_center"] = out_track["in_center"].astype(int)
    out_track["moving"] = out_track["moving"].astype(int)
    out_track["detected"] = out_track["detected"].astype(int)
    out_track.to_csv(out_dir / f"{stem}_track.csv", index=False)

    stats.to_csv(out_dir / f"{stem}_summary.csv", index=False, float_format="%.4f")

    save_trajectory_pdf(df, out_dir / f"{stem}_trajectory.pdf")

    write_summary_txt(out_dir / f"{stem}_summary.txt", video_path, native_fps, total_frames,
                      duration_sec, stim_t, dt, stats)

    print(f"  Results saved to: {out_dir}")

    stats = stats.copy()
    stats.insert(0, "stim_onset_s", stim_t)
    stats.insert(0, "video", video_path.name)
    return stats


def write_summary_txt(txt_path, video_path, native_fps, total_frames, duration_sec, stim_t, dt, stats):
    s = {r["window"]: r for _, r in stats.iterrows()}

    lines = [
        "Open Field Optogenetics Tracking Summary",
        "=" * 66,
        "",
        f"Video file: {video_path.name}",
        f"Video full path: {video_path}",
        f"Native FPS: {native_fps:.6f}",
        f"Total frames: {total_frames}",
        f"Video duration (s): {duration_sec:.3f}",
        f"Analysis sampling interval (s): {dt:.5f}  (target {ANALYSIS_FPS:.1f} fps)",
        "",
        f"Arena: {ARENA_SIZE_CM:.1f} x {ARENA_SIZE_CM:.1f} cm (square)",
        f"Center zone: central {CENTER_SIZE_CM:.1f} x {CENTER_SIZE_CM:.1f} cm "
        f"(x and y from {CENTER_LO:.1f} to {CENTER_HI:.1f} cm)",
        f"Stimulation onset time (s): {stim_t:.3f}",
        "",
    ]

    for name in WINDOW_NAMES:
        r = s[name]
        lines += [
            f"[{WINDOW_LABELS[name]}]  {r['start_s']:.3f} s to {r['end_s']:.3f} s",
            f"  Trajectory distance (cm):            {r['distance_cm']:.3f}",
            f"  Moving time (s):                     {r['moving_time_s']:.3f}",
            f"  Stationary time (s):                 {r['stationary_time_s']:.3f}",
            f"  Moving (% of classified time):       {r['moving_pct_of_classified_time']:.2f}",
            f"  Mean speed, all time (cm/s):         {r['mean_speed_cm_s']:.3f}",
            f"  Bout speed, moving only (cm/s):      {r['bout_speed_cm_s']:.3f}",
            f"  Peak speed (cm/s):                   {r['peak_speed_cm_s']:.3f}",
            f"  Movement bouts (number):             {int(r['n_bouts'])}",
            f"  Mean bout duration (s):              {r['mean_bout_duration_s']:.3f}",
            f"  Time in center zone (s):             {r['center_time_s']:.3f}",
            f"  Center time (% of tracked time):     {r['center_pct_of_tracked_time']:.2f}",
            f"  Tracked time (s):                    {r['tracked_time_s']:.3f}",
            f"  Detected points:                     {int(r['detected_points'])} / {int(r['sampled_points'])} sampled "
            f"({r['detection_rate_pct']:.1f}%)",
            "",
        ]

    ratio_text = "N/A (pre-stimulation distance is 0 or unavailable)"
    if s["pre"]["distance_cm"] > 0:
        ratio_text = f"{s['post']['distance_cm'] / s['pre']['distance_cm']:.3f}"
    lines += [
        f"Post-stimulation / Pre-stimulation distance ratio: {ratio_text}",
        "",
        "Notes:",
        f"  - Moving = smoothed speed >= {MOVE_SPEED_THRESH_CM_S:g} cm/s (displacement over {MOVE_SMOOTH_S:g} s); pauses",
        f"    shorter than {MIN_PAUSE_S:g} s inside a movement are bridged, movements shorter than {MIN_BOUT_S:g} s are ignored.",
        "  - Mean speed = distance / time over all tracked time (moving + stationary); it includes small tracking jitter.",
        "  - Bout speed = mean smoothed speed during the movement bouts counted in that window (stationary time excluded).",
        "  - Speed at a sample uses positions up to half the smoothing window before/after it, so moving time",
        "    can spill by a fraction of a second across a window boundary.",
        "  - Each bout is counted once, in the window containing its midpoint, with its full duration.",
        "    Samples inside tracking gaps are not classified (neither moving nor stationary).",
        "  - Distance is the sum of step lengths between consecutive tracked samples; steps",
        "    involving a missing sample are skipped. A step is assigned to the window of its later sample.",
        "  - Center time = number of tracked samples inside the center zone x sampling interval.",
        "    Gaps of <= " + str(MAX_GAP_FILL) + " samples are interpolated; longer gaps are not counted.",
        "  - If the detection rate is low, distance and center time are underestimated.",
        "",
    ]

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# Main
# ============================================================
def main():
    folder_path = choose_folder_dialog()
    if folder_path is None:
        print("No folder was selected. Exiting.")
        return

    video_files = list_video_files(folder_path)
    if not video_files:
        print("No video files were found in this folder.")
        print(f"Supported extensions: {sorted(VIDEO_EXTENSIONS)}")
        return

    print("")
    print("=" * 70)
    print(f"Selected folder: {folder_path}")
    print(f"Found {len(video_files)} video file(s):")
    for i, v in enumerate(video_files, start=1):
        print(f"{i}. {v.name}")

    print("")
    print("Step 1: For each video, click the arena corners and enter the stim time.")
    print("Step 2: After all videos are set up, they will be processed automatically.")

    all_metadata = []
    for i, video_path in enumerate(video_files, start=1):
        print("")
        print(f"[Metadata collection {i}/{len(video_files)}]")
        metadata = collect_video_metadata(video_path)
        if metadata is not None:
            all_metadata.append(metadata)

    cv2.destroyAllWindows()

    if not all_metadata:
        print("\nNo videos were set up for processing. Exiting.")
        return

    print("")
    print("=" * 70)
    print("Metadata collection complete. Processing all videos now...")

    all_stats = []
    failed = []
    for i, metadata in enumerate(all_metadata, start=1):
        print("")
        print(f"[Processing {i}/{len(all_metadata)}]")
        try:
            all_stats.append(process_one_video(metadata))
        except Exception as exc:
            failed.append((metadata["video_path"].name, exc))
            print(f"  FAILED: {metadata['video_path'].name}: {exc}")
            traceback.print_exc()

    if all_stats:
        batch_csv = folder_path / "batch_summary.csv"
        pd.concat(all_stats, ignore_index=True).to_csv(batch_csv, index=False, float_format="%.4f")
        print("")
        print(f"Batch summary (all videos): {batch_csv}")

    print("")
    print("=" * 70)
    print(f"Done. {len(all_stats)} video(s) processed, {len(failed)} failed.")
    for name, exc in failed:
        print(f"  FAILED: {name}: {exc}")


if __name__ == "__main__":
    main()