"""Internal split helper. You may replace the split and training logic."""
import json
from pathlib import Path
import numpy as np
import torch


def indices(labels, n_per_class=None, seed=0):
    # Full training pool unless the participant reserves a subset.
    n = len(labels)
    if n_per_class is None:
        return np.arange(n), np.array([], dtype=np.int64)
    if not 0 <= n_per_class < n // 100:
        raise ValueError("每类至少留下一个训练样本")
    rng = np.random.default_rng(seed)
    mask = np.zeros(n, dtype=bool)
    for c in range(100):
        mask[rng.permutation(np.flatnonzero(labels == c))[:n_per_class]] = True
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def load_pool(data_dir, out_dir, n_per_class=None, seed=0):
    with np.load(Path(data_dir) / "train.npz", allow_pickle=False) as data:
        images, labels = data["images"], data["labels"]
    tr, va = indices(labels, n_per_class, seed)
    Path(out_dir, "val_ids.json").write_text(json.dumps(va.tolist()))

    def select(idx):
        return (torch.from_numpy(images[idx]).permute(0, 3, 1, 2).contiguous(),
                torch.from_numpy(labels[idx]).long())
    return *select(tr), *select(va)
