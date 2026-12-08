import os
import random
import threading
import time
from collections import deque
from typing import Deque, List, Optional

import numpy as np
import matplotlib.pyplot as plt

# ========== 画布与参数 ==========
CANVAS_W = 574
CANVAS_H = 760
CONTENT_W = 514
CONTENT_H = 700
MARGIN_RIGHT = 30
MARGIN_BOTTOM = 30
CONTENT_LEFT = CANVAS_W - MARGIN_RIGHT - CONTENT_W
CONTENT_BOTTOM = MARGIN_BOTTOM
DPI = 100

LINES = 40
UPSCALE_INTERP = 30
BASE_LINEWIDTH = 1.8

# （旧版保留但不再使用，仅手动/兼容时可用）
EEG_FIXED = [10, 14, 55, 59]  # 0-based

# ========== 实用 ==========
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p

def smooth_array(arr: np.ndarray, window: int = 7, sigma: Optional[float] = None):
    # 供旧的 render_waves_from_eeg 使用；“原算法”在类里有自带版本
    if arr.size <= 2:
        return arr.copy()
    window = int(max(3, window))
    if window % 2 == 0:
        window += 1
    if sigma is None:
        sigma = window / 6.0
    x = np.arange(window) - window // 2
    k = np.exp(-(x ** 2) / (2 * sigma * sigma))
    k /= k.sum()
    pad = len(k) // 2
    padded = np.pad(arr, (pad, pad), mode='reflect')
    smoothed = np.convolve(padded, k, mode='same')[pad:-pad]
    return smoothed

def pick_two_distinct(items: List[str]) -> List[str]:
    cands = [s for s in items if isinstance(s, str) and s.strip()]
    if len(cands) <= 2:
        return cands
    cands = sorted(set(cands), key=lambda s: (-len(s), s))
    a = cands[0]
    b = max(cands[1:], key=lambda s: len(set(s) ^ set(a))) if len(cands) > 1 else ""
    return [a, b]

# ========== EEG 缓冲器 ==========
class EEGBuffer:
    def __init__(self, seconds: int, expect_hz: float = 16.0):
        self.seconds = seconds
        self.expect_hz = expect_hz
        self.maxlen = max(1, int(seconds * expect_hz))
        self.frames: Deque[np.ndarray] = deque(maxlen=self.maxlen)
        self.lock = threading.Lock()
        self.last_channels = 0

    def push(self, values: List[float]):
        arr = np.array(values, dtype=np.float32)
        with self.lock:
            self.frames.append(arr)
            self.last_channels = max(self.last_channels, arr.shape[0])

    def clear(self):
        with self.lock:
            self.frames.clear()

    def len(self) -> int:
        with self.lock:
            return len(self.frames)

    def get_recent_matrix(self) -> np.ndarray:
        with self.lock:
            if not self.frames:
                return np.zeros((0, 0), dtype=np.float32)
            mat = np.stack(list(self.frames), axis=0)
        return mat

    def extract_channels(self, indices_0based: List[int]) -> np.ndarray:
        mat = self.get_recent_matrix()
        if mat.size == 0:
            return np.zeros((0, len(indices_0based)), dtype=np.float32)
        T = mat.shape[0]
        C = mat.shape[1] if mat.ndim == 2 else 0
        out = np.zeros((T, len(indices_0based)), dtype=np.float32)
        for j, ch in enumerate(indices_0based):
            if C > 0 and ch < C:
                out[:, j] = mat[:, ch]
            else:
                out[:, j] = 0.0
        return out

# ========== WaveRenderer ==========
class WaveRenderer:
    def __init__(self, rotate_180: bool = False, output_dir: str = "prints"):
        self.rotate_180 = rotate_180
        self.output_dir = ensure_dir(output_dir)

    def _new_axis(self):
        fig_w_in = CANVAS_W / DPI
        fig_h_in = CANVAS_H / DPI
        fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=DPI, facecolor="white")
        left_frac = CONTENT_LEFT / CANVAS_W
        bottom_frac = CONTENT_BOTTOM / CANVAS_H
        width_frac = CONTENT_W / CANVAS_W
        height_frac = CONTENT_H / CANVAS_H
        ax = fig.add_axes([left_frac, bottom_frac, width_frac, height_frac])
        return fig, ax

    # ---------- 旧的“4通道合成驱动风格”（保留以便切换/对比） ----------
    def render_waves_from_eeg(self, eeg_series: np.ndarray, out_name: str = "simple_40_waves.png",
                              intensity: float = 1.2, min_gap: float = 0.12):
        from matplotlib.collections import LineCollection
        T = eeg_series.shape[0]
        if T < 4:
            eeg_series = np.zeros((120, 4), dtype=np.float32)
            T = 120
        t = np.linspace(0, 1, T)

        K = eeg_series.shape[1] if eeg_series.ndim == 2 else 1
        drive = np.zeros(T, dtype=np.float32)
        for k in range(K):
            x = eeg_series[:, k]
            x = x - np.mean(x)
            std = np.std(x) + 1e-6
            x = (x / std) * 0.6
            x = smooth_array(x, window=7, sigma=2.0)
            phase = (k + 1) * 0.6
            drive += np.sin(2 * np.pi * (t * (1.0 + 0.2 * k)) + phase) * 0.15 + x * 0.25

        drive = smooth_array(drive, window=9, sigma=3.0)
        drive = np.clip(drive, -0.8, 0.8) * intensity

        fig, ax = self._new_axis()
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(-0.5, LINES - 0.5)
        ax.set_xticks([]); ax.set_yticks([])
        for side in ["top", "right", "bottom", "left"]:
            ax.spines[side].set_visible(False)

        lines_data = []
        for i in range(LINES):
            vertical = (LINES - 1 - i) * 1.0
            delay = i * 0.10
            strength = (1.0 - i / (LINES - 1)) * 0.85 + 0.15
            shaped = vertical + smooth_array(
                np.interp(t, t, drive) * strength + 0.08 * np.sin(2*np.pi*(t*2.0 + delay)),
                window=7, sigma=2.0
            )
            if i > 0 and lines_data:
                mindiff = np.min(lines_data[-1] - shaped)
                if mindiff < min_gap:
                    shaped -= (min_gap - mindiff)

            lw = np.ones(T) * BASE_LINEWIDTH
            threshold = 0.15
            peaks, valleys = [], []
            s = shaped
            for j in range(1, T - 1):
                if s[j] > s[j - 1] and s[j] > s[j + 1]:
                    left_valley = s[max(0, j - 3):j].min() if j > 3 else s[0]
                    right_valley = s[j + 1:min(T, j + 4)].min() if j < T - 4 else s[-1]
                    if s[j] - max(left_valley, right_valley) > threshold:
                        peaks.append(j)
                elif s[j] < s[j - 1] and s[j] < s[j + 1]:
                    left_peak = s[max(0, j - 3):j].max() if j > 3 else s[0]
                    right_peak = s[j + 1:min(T, j + 4)].max() if j < T - 4 else s[-1]
                    if min(left_peak, right_peak) - s[j] > threshold:
                        valleys.append(j)
            for j in range(T):
                d = min([abs(j - p) for p in peaks] + [abs(j - v) for v in valleys] + [9999])
                if d < 3:
                    factor = 1 - (d / 3.0)
                    sharp = factor ** 3
                    lw[j] = BASE_LINEWIDTH + sharp * 19.2
            lw = smooth_array(lw, window=7, sigma=2.0)

            ti = np.linspace(t[0], t[-1], T * UPSCALE_INTERP)
            si = np.interp(ti, t, shaped)
            lwi = np.interp(ti, t, lw)

            points = np.array([ti, si]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)

            lc = LineCollection(segments, linewidths=lwi[:-1], colors='black',
                                capstyle='round', joinstyle='round', antialiaseds=True)
            ax.add_collection(lc)
            lines_data.append(shaped)

        if self.rotate_180:
            ax.invert_xaxis()
            ax.invert_yaxis()

        out_path = os.path.join(self.output_dir, out_name)
        plt.savefig(out_path, dpi=DPI, facecolor='white', edgecolor='none', bbox_inches=None, pad_inches=0)
        plt.close(fig)
        print(f"[WAVES] 已保存：{out_path}")
        return out_path

    # ---------- 合入“原始40线风格”的全部方法 ----------
    @staticmethod
    def _gaussian_kernel(window: int, sigma: Optional[float] = None):
        window = int(max(3, window))
        if window % 2 == 0:
            window += 1
        if sigma is None:
            sigma = window / 6.0
        x = np.arange(window) - window // 2
        k = np.exp(-(x ** 2) / (2 * sigma * sigma))
        k /= k.sum()
        return k

    @classmethod
    def _smooth_array(cls, arr: np.ndarray, window: int = 7, sigma: Optional[float] = None):
        if arr.size <= 2:
            return arr.copy()
        kernel = cls._gaussian_kernel(window, sigma)
        pad = len(kernel) // 2
        padded = np.pad(arr, (pad, pad), mode='reflect')
        smoothed = np.convolve(padded, kernel, mode='same')[pad:-pad]
        return smoothed

    def _prepare_waves_from_matrix(self, time_relative: np.ndarray, data_mat: np.ndarray,
                                   intensity_factor: float = 1.0, min_gap: float = 0.12):
        n_time, n_ch = data_mat.shape
        if n_ch <= 0:
            data_mat = np.zeros((n_time, 40), dtype=np.float32)
            n_ch = 40
        if n_ch < 40:
            reps = int(np.ceil(40 / n_ch))
            data_mat = np.concatenate([data_mat] * reps, axis=1)[:, :40]
        else:
            data_mat = data_mat[:, :40]

        wave_data_list = []
        for i in range(40):
            data = data_mat[:, i]
            if len(data) > 1:
                mean_val = np.mean(data)
                if abs(mean_val) < 1e-9:
                    data_relative = data * 0.0
                else:
                    data_relative = (data - mean_val) / mean_val * 100.0
                data_enhanced = data_relative * 3 * intensity_factor
                if np.std(data_enhanced) > 1e-6:
                    data_normalized = data_enhanced / np.std(data_enhanced) * 0.4 * intensity_factor
                else:
                    data_normalized = data_enhanced
            else:
                data_normalized = np.zeros_like(data)
            clip_base = 0.45 * min(intensity_factor, 1.25)
            data_normalized = np.clip(data_normalized, -clip_base, clip_base)
            data_normalized = self._smooth_array(data_normalized, window=7, sigma=2.0)
            vertical_offset = (39 - i) * 1.0
            wave_data = data_normalized + vertical_offset
            wave_data_list.append(wave_data)
        return wave_data_list

    def _add_neighbor_influence(self, distortion_factors, wave_data_list, time_relative):
        influence_radius = 4
        influence_strength = 0.15
        original_distortions = [factor.copy() for factor in distortion_factors]
        for i in range(len(wave_data_list)):
            for t_idx in range(len(time_relative)):
                total_influence = 0
                weight_sum = 0
                for neighbor in range(max(0, i - influence_radius),
                                       min(len(wave_data_list), i + influence_radius + 1)):
                    if neighbor != i:
                        distance = abs(neighbor - i)
                        weight = 1.0 / (distance + 1) ** 1.5
                        total_influence += original_distortions[neighbor][t_idx] * weight
                        weight_sum += weight
                if weight_sum > 0:
                    average_influence = total_influence / weight_sum
                    time_factor = 1.0 + 0.2 * np.sin(2 * np.pi * t_idx / len(time_relative))
                    distortion_factors[i][t_idx] += average_influence * influence_strength * time_factor

    def _create_ocean_wave_effect(self, wave_data_list, time_relative, intensity_factor: float = 1.0):
        distortion_factors = [np.zeros(len(time_relative)) for _ in range(len(wave_data_list))]
        wave_period = len(time_relative) / 2.5
        wave_amplitude = 0.50 * intensity_factor
        for wave_layer in range(4):
            layer_period = wave_period / (wave_layer + 1)
            layer_amplitude = wave_amplitude / (wave_layer + 1)
            for i in range(len(wave_data_list)):
                depth_phase = (i / len(wave_data_list)) * np.pi * 0.7
                time_delay = i * 0.15
                for t_idx, base_t in enumerate(time_relative):
                    t = base_t + time_delay
                    main_wave = np.sin(2 * np.pi * t / layer_period + depth_phase) * layer_amplitude
                    secondary_wave = np.sin(2 * np.pi * t / (layer_period * 0.25)) * layer_amplitude * 0.3
                    noise = np.sin(2 * np.pi * t / (layer_period * 0.15) + np.pi * i / 20) * layer_amplitude * 0.25
                    position_factor = 1.0 - (i / len(wave_data_list)) * 0.5
                    wave_strength = (main_wave + secondary_wave + noise) * position_factor
                    nonlinear_factor = 1.0 + 0.3 * np.sin(wave_strength * 3)
                    distortion_factors[i][t_idx] += wave_strength * nonlinear_factor
        self._add_neighbor_influence(distortion_factors, wave_data_list, time_relative)
        for i in range(len(distortion_factors)):
            distortion_factors[i] = self._smooth_array(distortion_factors[i], window=9, sigma=3.0)
        distortion_factors = [f * (0.85 + 0.10 * (intensity_factor - 1)) for f in distortion_factors]
        return distortion_factors

    def _draw_40_waves_like_original(self, time_relative, waves, output_path, rotate_180=False,
                                     vary_linewidth_by_peaks=True):
        from matplotlib.collections import LineCollection

        fig_w_in = CANVAS_W / DPI
        fig_h_in = CANVAS_H / DPI
        fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=DPI, facecolor='white')
        left_frac = CONTENT_LEFT / CANVAS_W
        bottom_frac = CONTENT_BOTTOM / CANVAS_H
        width_frac = CONTENT_W / CANVAS_W
        height_frac = CONTENT_H / CANVAS_H
        ax = fig.add_axes([left_frac, bottom_frac, width_frac, height_frac])

        for i in range(len(waves)):
            distorted_wave_data = waves[i]
            if vary_linewidth_by_peaks:
                linewidths = np.ones(len(time_relative)) * BASE_LINEWIDTH
                peaks, valleys = [], []
                threshold = 0.15
                for j in range(1, len(distorted_wave_data) - 1):
                    if distorted_wave_data[j] > distorted_wave_data[j-1] and distorted_wave_data[j] > distorted_wave_data[j+1]:
                        left_valley = min(distorted_wave_data[max(0, j-3):j]) if j > 3 else distorted_wave_data[0]
                        right_valley = min(distorted_wave_data[j+1:min(len(distorted_wave_data), j+4)]) if j < len(distorted_wave_data)-4 else distorted_wave_data[-1]
                        peak_height = distorted_wave_data[j] - max(left_valley, right_valley)
                        if peak_height > threshold: peaks.append(j)
                    elif distorted_wave_data[j] < distorted_wave_data[j-1] and distorted_wave_data[j] < distorted_wave_data[j+1]:
                        left_peak = max(distorted_wave_data[max(0, j-3):j]) if j > 3 else distorted_wave_data[0]
                        right_peak = max(distorted_wave_data[j+1:min(len(distorted_wave_data), j+4)]) if j < len(distorted_wave_data)-4 else distorted_wave_data[-1]
                        valley_depth = min(left_peak, right_peak) - distorted_wave_data[j]
                        if valley_depth > threshold: valleys.append(j)
                for j in range(len(distorted_wave_data)):
                    d = min([abs(j-p) for p in peaks] + [abs(j-v) for v in valleys] + [9999])
                    if d < 3:
                        factor = 1 - (d/3.0)
                        sharp = factor ** 3
                        linewidths[j] = BASE_LINEWIDTH + sharp * 19.2
                smoothed_linewidths = self._smooth_array(linewidths, window=7, sigma=2.0)
            else:
                smoothed_linewidths = np.ones(len(time_relative)) * BASE_LINEWIDTH

            interp_factor = UPSCALE_INTERP
            time_interp = np.linspace(time_relative[0], time_relative[-1], len(time_relative) * interp_factor)
            wave_data_interp = np.interp(time_interp, time_relative, distorted_wave_data)
            linewidths_interp = np.interp(time_interp, time_relative, smoothed_linewidths)

            points = np.array([time_interp, wave_data_interp]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            lc = LineCollection(segments, linewidths=linewidths_interp[:-1], colors='black',
                                capstyle='round', joinstyle='round', antialiaseds=True)
            ax.add_collection(lc)

        ax.set_xlim(time_relative[0], time_relative[-1])
        ax.set_ylim(-0.5, 39.5)
        ax.set_xticks([]); ax.set_yticks([])
        for side in ('top', 'right', 'bottom', 'left'):
            ax.spines[side].set_visible(False)

        if rotate_180:
            ax.invert_xaxis(); ax.invert_yaxis()

        out_path = os.path.join(self.output_dir, output_path)
        plt.savefig(out_path, dpi=DPI, facecolor='white', edgecolor='none', bbox_inches=0, pad_inches=0)
        plt.close(fig)
        print(f"[WAVES] 已保存：{out_path}")
        return out_path

    def render_waves_like_original(self, eeg_matrix_TxC: np.ndarray, seconds: float,
                                   out_name: str = "simple_40_waves.png",
                                   intensity: float = 1.2, min_gap: float = 0.12):
        if eeg_matrix_TxC.size == 0:
            eeg_matrix_TxC = np.zeros((int(max(30, seconds * 16)), 40), dtype=np.float32)
        T = eeg_matrix_TxC.shape[0]
        time_relative = np.linspace(0.0, max(1e-6, seconds), T)

        waves = self._prepare_waves_from_matrix(time_relative, eeg_matrix_TxC,
                                                intensity_factor=intensity, min_gap=min_gap)
        distortion = self._create_ocean_wave_effect(waves, time_relative, intensity_factor=intensity)
        waves = [self._smooth_array(waves[i] + distortion[i], window=7, sigma=2.0) for i in range(40)]

        for i in range(39):
            diff = waves[i] - waves[i+1]
            md = np.min(diff)
            if md < min_gap:
                waves[i+1] -= (min_gap - md)

        return self._draw_40_waves_like_original(time_relative, waves, out_name,
                                                 rotate_180=self.rotate_180)

