import numpy as np


class DG:
    def __init__(self, gain=1.0, mode="fixed"):
        self.gain = gain
        self.mode = mode

    def compute_gain_from_stat(self, ae_stat, target_brightness=0.5):
        global_avg = ae_stat.get("global_avg", 0.0)
        gain = target_brightness / (global_avg + 1e-6)
        return float(np.clip(gain, 0.25, 4.0))

    def __call__(self, img, ae_stat=None):
        gain = self.gain
        if self.mode == "auto" and ae_stat is not None:
            gain = self.compute_gain_from_stat(ae_stat)
        out = img * gain
        return np.clip(out, 0.0, 1.0).astype(np.float32)
