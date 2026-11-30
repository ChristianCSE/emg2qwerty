from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
from emg2qwerty.data import WindowedEMGDataset

cfg = OmegaConf.load("config/user/single_user.yaml")
lens = []
for s in cfg.dataset.train:
    ds = WindowedEMGDataset(Path("data") / f"{s.session}.hdf5", window_length=8000, padding=(1800, 200), jitter=False)
    for i in range(len(ds)):
        _, labels = ds[i]
        lens.append(len(labels))
lens = np.array(lens)
frames = 8000 // 16  # output frames covering the 4 s labeled region
print(f"windows {len(lens)}, characters per window: mean {lens.mean():.1f}, median {np.median(lens):.0f}")
print(
    f"Frames per character: {frames / lens.mean():.1f}, "
    f"Maximum nominal blank share: "
    f"{1 - lens.mean() / frames:.1%}"
)