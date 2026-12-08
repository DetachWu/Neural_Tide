"""Render a reproducible print from synthetic channels."""
import random
import matplotlib
matplotlib.use("Agg")
import numpy as np
from waves import WaveRenderer

if __name__ == "__main__":
    random.seed(7)
    np.random.seed(7)
    t = np.linspace(0, 12, 192)[:, None]
    phase = np.arange(40)[None, :] / 7
    swell = np.exp(-((t - 6 - np.sin(phase)) / 2.2) ** 2)
    data = (0.15 + swell) * np.sin(3*t + phase) + 0.05*np.random.randn(192, 40)
    WaveRenderer(output_dir=".").render_waves_like_original(data, 12, "tide.png")
