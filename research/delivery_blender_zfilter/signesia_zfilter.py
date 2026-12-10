#!/usr/bin/env python3
"""Signesia Plug-and-Play Z-Axis Temporal Filter (JSON -> JSON) untuk Tim Blender 3D.

Self-contained (hanya butuh `numpy`, sudah bawaan Python Blender `bpy`!).
Mengemas 3 preset pemenang resmi hasil evaluasi 761 klip BISINDO Signesia:
  1. `offline` (Default — Pemenang Kamus Offline):
     Savitzky-Golay Centered (W=7, p=2) — MSJ -94.8%, DTW 8.56, Amp 91.3%, lag 0 frame.
  2. `realtime` (Pemenang Live Streaming):
     Kalman 2D Constant-Velocity Causal (q=1e6, R=100) — MSJ -93.2%, Amp 92.5%, lag 0.65f.
  3. `ultra_smooth` (Alternatif Cinema Offline):
     Kalman 2D RTS Smoother (q=1e7, R=100) — MSJ -99.85%, lag 0 frame.

Cara pakai CLI ("colok kabel"):
    python signesia_zfilter.py input.json output_smooth.json
    python signesia_zfilter.py input.json output_smooth.json --preset realtime
    python signesia_zfilter.py input_folder/ output_folder/ --preset offline --depth-axis y

Cara pakai langsung di Python / Blender Scripting Tab:
    from signesia_zfilter import smooth_motion_json, smooth_motion_dict
    smooth_motion_json("gerak_raw.json", "gerak_smooth.json", preset="offline")
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any, Literal
import numpy as np

PresetName = Literal["offline", "realtime", "ultra_smooth"]
AxisName = Literal["x", "y", "z"]
AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


# === 1. CORE FILTERS (Self-Contained, Verified 32/32 TDD Signesia) ===

def _find_contiguous_valid_segments(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    in_seg = False
    start = 0
    for t, val in enumerate(mask_1d):
        if val and not in_seg:
            start = t
            in_seg = True
        elif not val and in_seg:
            segments.append((start, t))
            in_seg = False
    if in_seg:
        segments.append((start, len(mask_1d)))
    return segments


def _sg_centered_1d(z_seg: np.ndarray, window_size: int = 7, polyorder: int = 2) -> np.ndarray:
    """Savitzky-Golay Centered (Vandermonde Least-Squares, boundary='interp')."""
    L = len(z_seg)
    if L == 0:
        return np.empty(0, dtype=np.float64)
    z = z_seg.astype(np.float64, copy=False)
    if L <= polyorder + 1:
        return z.copy()
    if L < window_size:
        u = np.arange(L, dtype=np.float64) - 0.5 * (L - 1)
        A = np.vander(u, N=polyorder + 1, increasing=True)
        return A @ (np.linalg.pinv(A) @ z)

    k = (window_size - 1) // 2
    u = np.arange(-k, k + 1, dtype=np.float64)
    A = np.vander(u, N=polyorder + 1, increasing=True)
    pinv_A = np.linalg.pinv(A)
    weights = pinv_A[0]
    edge_proj = A @ pinv_A

    out = np.empty(L, dtype=np.float64)
    out[k : L - k] = np.convolve(z, weights[::-1], mode="valid")
    if k > 0:
        out[:k] = edge_proj[:k] @ z[:window_size]
        out[L - k :] = edge_proj[window_size - k :] @ z[L - window_size :]
    return out


def _kalman_1d(
    z_seg: np.ndarray,
    t_ms_seg: np.ndarray,
    process_noise: float = 1e6,
    measurement_noise: float = 100.0,
    rts: bool = False,
    fallback_dt_s: float = 1.0 / 30.0,
) -> np.ndarray:
    """Kalman 2D Constant-Velocity (Joseph-form update + opsional RTS Smoother)."""
    L = len(z_seg)
    if L == 0:
        return np.empty(0, dtype=np.float64)
    z = z_seg.astype(np.float64, copy=False)
    t_ms = t_ms_seg.astype(np.float64, copy=False)
    if L == 1:
        return z.copy()

    q, R = float(process_noise), float(measurement_noise)
    x_filt = np.empty((L, 2), dtype=np.float64)
    P_filt = np.empty((L, 2, 2), dtype=np.float64)
    x_pred = np.empty((L, 2), dtype=np.float64)
    P_pred = np.empty((L, 2, 2), dtype=np.float64)
    dt_arr = np.empty(L, dtype=np.float64)

    x_curr = np.array([float(z[0]), 0.0], dtype=np.float64)
    P_curr = np.array([[R, 0.0], [0.0, 100.0 * R]], dtype=np.float64)
    x_filt[0], P_filt[0], x_pred[0], P_pred[0], dt_arr[0] = x_curr, P_curr, x_curr, P_curr, fallback_dt_s
    last_dt = fallback_dt_s

    for k in range(1, L):
        dt = (float(t_ms[k]) - float(t_ms[k - 1])) * 1e-3
        if not math.isfinite(dt) or dt <= 0.0:
            dt = last_dt
        else:
            last_dt = dt
        dt_arr[k] = dt

        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        p00, p01, p10, p11 = P_curr[0, 0], P_curr[0, 1], P_curr[1, 0], P_curr[1, 1]

        xp0 = x_curr[0] + dt * x_curr[1]
        xp1 = x_curr[1]
        pp00 = p00 + dt * (p10 + p01) + dt2 * p11 + 0.25 * q * dt4
        pp01 = p01 + dt * p11 + 0.5 * q * dt3
        pp10 = p10 + dt * p11 + 0.5 * q * dt3
        pp11 = p11 + q * dt2

        x_p = np.array([xp0, xp1], dtype=np.float64)
        P_p = np.array([[pp00, pp01], [pp10, pp11]], dtype=np.float64)
        x_pred[k], P_pred[k] = x_p, P_p

        S = pp00 + R
        k0, k1 = pp00 / S, pp10 / S
        innov = float(z[k]) - xp0
        x_curr = np.array([xp0 + k0 * innov, xp1 + k1 * innov], dtype=np.float64)
        I_KH = np.array([[1.0 - k0, 0.0], [-k1, 1.0]], dtype=np.float64)
        K_vec = np.array([[k0], [k1]], dtype=np.float64)
        P_curr = I_KH @ P_p @ I_KH.T + R * (K_vec @ K_vec.T)
        x_filt[k], P_filt[k] = x_curr, P_curr

    if not rts:
        return x_filt[:, 0]

    x_smooth = x_filt.copy()
    for k in range(L - 2, -1, -1):
        dt = dt_arr[k + 1]
        F_next = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        rhs = F_next @ P_filt[k].T
        try:
            G_T = np.linalg.solve(P_pred[k + 1], rhs)
        except np.linalg.LinAlgError:
            G_T = np.linalg.pinv(P_pred[k + 1]) @ rhs
        x_smooth[k] = x_filt[k] + G_T.T @ (x_smooth[k + 1] - x_pred[k + 1])
    return x_smooth[:, 0]


def smooth_1d_series(
    values: np.ndarray,
    valid_mask: np.ndarray,
    timestamps_ms: np.ndarray,
    preset: PresetName = "offline",
) -> np.ndarray:
    """Memfilter satu deret waktu 1D (hanya pada segmen kontigu valid)."""
    if preset not in ("offline", "realtime", "ultra_smooth"):
        raise ValueError(f"preset tidak valid: {preset}. Pilih 'offline', 'realtime', atau 'ultra_smooth'.")

    out = values.astype(np.float64, copy=True)
    for s, e in _find_contiguous_valid_segments(valid_mask):
        if e - s < 2:
            continue
        seg_z = out[s:e]
        seg_t = timestamps_ms[s:e]
        if preset == "offline":
            out[s:e] = _sg_centered_1d(seg_z, window_size=7, polyorder=2)
        elif preset == "realtime":
            out[s:e] = _kalman_1d(seg_z, seg_t, process_noise=1e6, measurement_noise=100.0, rts=False)
        else:
            out[s:e] = _kalman_1d(seg_z, seg_t, process_noise=1e7, measurement_noise=100.0, rts=True)
    return out


# === 2. UNIVERSAL JSON BRIDGE (Auto-Detect Format A, B, C, D) ===

def _extract_coord(point: Any, axis: AxisName) -> float | None:
    """Mengambil nilai koordinat (float) dari list [x,y,z] atau dict {'x','y','z'}."""
    if point is None:
        return None
    val = None
    if isinstance(point, dict):
        val = point.get(axis)
    elif isinstance(point, (list, tuple)):
        idx = AXIS_INDEX[axis]
        if len(point) > idx:
            val = point[idx]
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _set_coord(point: Any, axis: AxisName, new_val: float) -> None:
    """Menulis balik nilai koordinat terfilter tanpa menyentuh sumbu lain."""
    if isinstance(point, dict):
        point[axis] = round(float(new_val), 6)
    elif isinstance(point, list):
        point[AXIS_INDEX[axis]] = round(float(new_val), 6)


def _build_timestamps_ms(n_frames: int, payload: Any, fps_override: float | None) -> np.ndarray:
    """Membangun vektor timestamps_ms dari payload JSON atau fps."""
    if isinstance(payload, dict) and "timestamps_ms" in payload:
        ts = np.asarray(payload["timestamps_ms"], dtype=np.float64)
        if len(ts) == n_frames:
            return ts
    fps = fps_override
    if fps is None and isinstance(payload, dict):
        fps = payload.get("fps")
    safe_fps = float(fps) if (fps is not None and float(fps) > 0) else 30.0
    return np.arange(n_frames, dtype=np.float64) * (1000.0 / safe_fps)


def _filter_point_sequence(
    points: list[Any],
    timestamps_ms: np.ndarray,
    preset: PresetName,
    depth_axis: AxisName,
) -> None:
    """Memfilter satu deret titik [p_0, ..., p_{T-1}] in-place pada sumbu depth_axis."""
    T = len(points)
    vals = np.zeros(T, dtype=np.float64)
    mask = np.zeros(T, dtype=bool)
    for t, pt in enumerate(points):
        v = _extract_coord(pt, depth_axis)
        if v is not None:
            vals[t] = v
            mask[t] = True

    smoothed = smooth_1d_series(vals, mask, timestamps_ms, preset=preset)
    for t in range(T):
        if mask[t]:
            _set_coord(points[t], depth_axis, smoothed[t])


def smooth_motion_dict(
    payload: Any,
    preset: PresetName = "offline",
    depth_axis: AxisName = "z",
    fps: float | None = None,
) -> Any:
    """Menghaluskan sumbu kedalaman JSON gerakan (Format A, B, C, atau D) dan mengembalikan salinan baru."""
    out = copy.deepcopy(payload)

    # Format D: bare list of frames [[[x,y,z], ...], ...]
    if isinstance(out, list):
        frames = out
        if not frames:
            return out
        t_ms = _build_timestamps_ms(len(frames), None, fps)
        _smooth_frames_list(frames, t_ms, preset, depth_axis)
        return out

    if not isinstance(out, dict):
        raise ValueError("Format JSON tidak dikenali: root harus berupa dict atau list of frames.")

    # Format C: {"joints": {"right_wrist": [[x,y,z], ...], ...}}
    if "joints" in out and isinstance(out["joints"], dict):
        joints_dict = out["joints"]
        for joint_name, seq in joints_dict.items():
            if isinstance(seq, list) and len(seq) >= 2:
                t_ms = _build_timestamps_ms(len(seq), out, fps)
                _filter_point_sequence(seq, t_ms, preset, depth_axis)
    # Format A & B: {"frames": [...]}
    elif "frames" in out and isinstance(out["frames"], list):
        frames = out["frames"]
        if frames:
            t_ms = _build_timestamps_ms(len(frames), out, fps)
            _smooth_frames_list(frames, t_ms, preset, depth_axis)
    else:
        raise ValueError("JSON dict harus memiliki key 'frames' atau 'joints'.")

    out["signesia_zfilter_meta"] = {
        "preset": preset,
        "depth_axis": depth_axis,
        "algorithm": (
            "SavitzkyGolayZFilter(W=7, p=2, centered)" if preset == "offline"
            else "KalmanZFilter(q=1e6, R=100, causal)" if preset == "realtime"
            else "KalmanZFilter(q=1e7, R=100, rts_centered)"
        ),
    }
    return out


def _smooth_frames_list(
    frames: list[Any],
    timestamps_ms: np.ndarray,
    preset: PresetName,
    depth_axis: AxisName,
) -> None:
    """Menangani list frame baik berformat list landmark (A) maupun dict joint bernama (B)."""
    first = frames[0]
    # Format A2: [{"landmarks": [[x,y,z], ...]}, ...]
    if isinstance(first, dict) and "landmarks" in first and isinstance(first["landmarks"], list):
        n_pts = len(first["landmarks"])
        for idx in range(n_pts):
            seq = [f["landmarks"][idx] for f in frames]
            _filter_point_sequence(seq, timestamps_ms, preset, depth_axis)
        return

    # Format B: [{"right_wrist": {"x":..,"y":..,"z":..}, ...}, ...]
    if isinstance(first, dict):
        joint_names = sorted({k for f in frames if isinstance(f, dict) for k in f.keys()})
        for name in joint_names:
            seq = [f.get(name) if isinstance(f, dict) else None for f in frames]
            _filter_point_sequence(seq, timestamps_ms, preset, depth_axis)
        return

    # Format A1: [[[x,y,z], ...], ...]
    if isinstance(first, list):
        n_pts = len(first)
        for idx in range(n_pts):
            seq = [f[idx] if idx < len(f) else None for f in frames]
            _filter_point_sequence(seq, timestamps_ms, preset, depth_axis)
        return

    raise ValueError("Struktur elemen di dalam 'frames' tidak dikenali.")


def smooth_motion_json(
    input_path: str | Path,
    output_path: str | Path,
    preset: PresetName = "offline",
    depth_axis: AxisName = "z",
    fps: float | None = None,
) -> Path:
    """Plug-and-play: baca file JSON gerakan -> haluskan sumbu kedalaman -> tulis JSON baru."""
    in_p = Path(input_path)
    out_p = Path(output_path)
    payload = json.loads(in_p.read_text(encoding="utf-8"))
    smoothed = smooth_motion_dict(payload, preset=preset, depth_axis=depth_axis, fps=fps)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(smoothed, indent=2), encoding="utf-8")
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Signesia Plug-and-Play Z-Axis Temporal Filter (JSON -> JSON) untuk Blender 3D."
    )
    parser.add_argument("input", help="File .json atau folder berisi file .json")
    parser.add_argument("output", help="File .json output atau folder output")
    parser.add_argument(
        "--preset",
        choices=("offline", "realtime", "ultra_smooth"),
        default="offline",
        help="offline=SG Centered W=7,p=2 (default) | realtime=Kalman 2D Causal | ultra_smooth=Kalman RTS",
    )
    parser.add_argument(
        "--depth-axis",
        choices=("x", "y", "z"),
        default="z",
        help="Sumbu kedalaman yang dihaluskan (default 'z' MediaPipe; gunakan 'y' untuk koordinat Blender [x, depth, up])",
    )
    parser.add_argument("--fps", type=float, default=None, help="Override FPS jika tidak ada di JSON")
    args = parser.parse_args()

    in_p, out_p = Path(args.input), Path(args.output)
    if in_p.is_dir():
        out_p.mkdir(parents=True, exist_ok=True)
        files = sorted(in_p.glob("*.json"))
        for f in files:
            smooth_motion_json(f, out_p / f.name, preset=args.preset, depth_axis=args.depth_axis, fps=args.fps)
        print(f"[OK] {len(files)} file JSON dihaluskan (preset={args.preset}, axis={args.depth_axis}) -> {out_p}")
    else:
        smooth_motion_json(in_p, out_p, preset=args.preset, depth_axis=args.depth_axis, fps=args.fps)
        print(f"[OK] {in_p} -> {out_p} (preset={args.preset}, axis={args.depth_axis})")


if __name__ == "__main__":
    main()
