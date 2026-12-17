"""Load trusted, unaligned feature bundles and generate the paper's masks.

True denotes a retained position. Each modality gets its own training rates.
Only observed inputs, original padding masks and targets enter DREAM.
"""

import pickle
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

STREAMS = ("text", "audio", "vision")


def read_split(path, split):
    """Load a single split. Only open pickle files obtained from a trusted source."""
    with Path(path).open("rb") as stream:
        bundle = pickle.load(stream)
    return bundle[split]


class Observations(Dataset):
    """Store clean arrays once and apply a new missingness pattern on demand."""

    def __init__(self, config, split, rate=0.5, samples=None):
        if split not in {"train", "valid", "test"}:
            raise ValueError("Unknown split")
        self.split = split
        self.seed = config.seed
        self.settings = config.data
        data = read_split(self.settings.path, split) if samples is None else samples
        self.target = np.asarray(data["regression_labels"], dtype=np.float32).reshape(-1)
        n = len(self.target)
        self.ids = data["id"]
        self.text = np.asarray(data["text_bert"], dtype=np.float32)
        if self.text.ndim != 3 or self.text.shape[:2] != (n, 3):
            raise ValueError("text_bert must have shape [N, 3, tokens]")
        self.valid = {"text": self.text[:, 1].astype(bool)}
        self.ends = self.valid["text"].argmin(1) - 1
        self.features = {}
        self.padding = {}
        for key, dim in [("audio", config.model.audio_dim), ("vision", config.model.vision_dim)]:
            array = np.asarray(data[key], dtype=np.float32)
            if array.ndim != 3 or array.shape[0] != n or array.shape[-1] != dim:
                raise ValueError(f"{key} must have shape [{n}, steps, {dim}]")
            if key == "audio" and np.isneginf(array).any():
                array = array.copy()
                array[np.isneginf(array)] = 0
            self.features[key] = array
            lengths = np.asarray(data[key + "_lengths"]).reshape(n, 1)
            self.valid[key] = np.arange(array.shape[1])[None, :] < lengths
            # Padding is defined before erasure. The encoder skips the leading
            # summary position. Frame zero stays valid even on silent clips.
            flags = torch.from_numpy(array).sum(-1).eq(0)
            flags[:, 0] = False
            self.padding[key] = torch.nn.functional.pad(flags, (1, 0), value=False)
        if len(self.ids) != n or n == 0:
            raise ValueError("Sample and label counts must agree and be nonzero")
        self.noise = np.random.RandomState(self.settings.train_mask_seed)
        self.keep_clean = random.Random(self.settings.train_mask_seed)
        if split == "train":
            self.refresh(self.settings.initial_missing_high)
        else:
            self.set_rate(rate)

    def __len__(self):
        return len(self.target)

    def set_rate(self, rate):
        if self.split == "train" or not 0 <= rate <= 1:
            raise ValueError("A fixed rate in [0,1] is required for evaluation")
        # Reset the generator for every modality and rate to keep nested,
        # seed-specific masks identical to the benchmark evaluation protocol.
        draws = {
            k: np.random.RandomState(self.seed).random_sample(v.shape)
            for k, v in self.valid.items()
        }
        self.apply({k: (v > rate) & self.valid[k] for k, v in draws.items()})

    def refresh(self, upper):
        n = len(self)
        # Preserve the order of draws. Draw all utterance rates before the
        # position-level uniforms, then independently leave half of each stream clean.
        rates = self.noise.uniform(0, upper, size=(3, n, 1))
        masks = {}
        for i, key in enumerate(STREAMS):
            rates[i, self.keep_clean.sample(range(n), n // 2)] = 0
            valid = self.valid[key]
            masks[key] = (self.noise.random_sample(valid.shape) > rates[i]) & valid
        self.apply(masks)

    def apply(self, masks):
        retained = masks["text"]
        retained[:, 0] = True
        retained[np.arange(len(self)), self.ends] = True
        self.retained = masks
        # Use [UNK] for erased words. Preserve the attention mask, segment
        # IDs, first/last special tokens and original zero padding.
        self.masked_text = self.text.copy()
        self.masked_text[:, 0] = np.where(retained, self.text[:, 0], 100 * self.valid["text"])

    def __getitem__(self, i):
        # With the reference single-worker shuffle the refresh happens when
        # item zero is sampled, which can be in the middle of an epoch.
        if i == 0 and self.split == "train":
            self.refresh(self.settings.refresh_missing_high)
        row = {
            "index": i,
            "id": str(self.ids[i]),
            "labels": {"M": torch.tensor([self.target[i]], dtype=torch.float32)},
            "text_m": torch.from_numpy(self.masked_text[i]),
        }
        for key, frames in self.features.items():
            row[key + "_m"] = torch.from_numpy(frames[i] * self.retained[key][i, :, None])
            row[key + "_padding_mask"] = self.padding[key][i]
        return row

    def mask_state_dict(self):
        return {
            "n": len(self),
            "seed": self.settings.train_mask_seed,
            "noise": self.noise.get_state(),
            "keep_clean": self.keep_clean.getstate(),
            "masks": {name: x.copy() for name, x in self.retained.items()},
        }

    def load_mask_state_dict(self, state):
        if (
            state["n"] != len(self)
            or state["seed"] != self.settings.train_mask_seed
            or self.split != "train"
        ):
            raise ValueError("Incompatible training mask state")
        for key in STREAMS:
            mask = state["masks"][key]
            if mask.shape != self.valid[key].shape or mask.dtype != np.bool_:
                raise ValueError("Invalid saved masks")
        self.noise.set_state(state["noise"])
        self.keep_clean.setstate(state["keep_clean"])
        self.apply(state["masks"])


def make_loader(config, split, rate=0.5, shuffle=False, dataset=None):
    observed = dataset if dataset is not None else Observations(config, split, rate)
    return DataLoader(
        observed,
        batch_size=config.training.batch_size,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
        num_workers=0,
    )
