"""Reproducibility and learning-rate schedule for the paper's training runs."""

import os
import random
import numpy as np
import torch


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)


class PaperSchedule:
    """Linear warm-up, one transition step at the peak, then cosine decay."""

    def __init__(self, optimizer, epochs):
        self.optimizer = optimizer
        self.warmup = epochs / 10
        self.peak = [g["lr"] for g in optimizer.param_groups]
        self.cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=0.9 * epochs)
        self.completed = 0
        self.set_fraction(0.0)

    def set_fraction(self, factor):
        for group, lr in zip(self.optimizer.param_groups, self.peak):
            group["lr"] = lr * factor

    def step(self):
        self.completed += 1
        if self.completed <= self.warmup:
            self.set_fraction(self.completed / self.warmup)
        elif self.completed == int(self.warmup) + 1:
            self.set_fraction(1.0)
        else:
            self.cosine.step()

    def state_dict(self):
        return {"completed": self.completed, "cosine": self.cosine.state_dict()}

    def load_state_dict(self, state):
        self.completed = state["completed"]
        self.cosine.load_state_dict(state["cosine"])
