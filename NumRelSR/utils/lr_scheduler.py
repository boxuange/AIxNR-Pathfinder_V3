"""Learning rate schedulers with optional warmup wrapper."""

import math
import torch
from torch.optim.lr_scheduler import (
    OneCycleLR, CosineAnnealingWarmRestarts, ReduceLROnPlateau, LambdaLR
)
try:
    from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup
    transformers_available = True
except ImportError:
    transformers_available = False

class WarmupThenScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_steps, after_scheduler, base_lr=1e-6, max_lr=1e-3, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.after_scheduler = after_scheduler
        self.base_lr = base_lr
        self.max_lr = max_lr
        self.finished = False
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            return [self.base_lr + (self.max_lr - self.base_lr) * (self.last_epoch + 1) / self.warmup_steps for _ in self.optimizer.param_groups]
        else:
            if not self.finished:
                max_lrs = [self.max_lr for _ in self.optimizer.param_groups]
                self.after_scheduler.base_lrs = max_lrs
                if hasattr(self.after_scheduler, "_last_lr"):
                    self.after_scheduler._last_lr = max_lrs
                self.finished = True
            return self.after_scheduler.get_last_lr()

    def step(self, metrics=None):
        if self.last_epoch < self.warmup_steps:
            super().step()
        else:
            # First step after warmup: sync the wrapped scheduler to start from max_lr
            if not self.finished:
                max_lrs = [self.max_lr for _ in self.optimizer.param_groups]
                self.after_scheduler.base_lrs = max_lrs
                for param_group, lr in zip(self.optimizer.param_groups, max_lrs):
                    param_group["lr"] = lr
                self.finished = True

            if hasattr(self.after_scheduler, 'step'):
                if metrics is not None:
                    self.after_scheduler.step(metrics)
                else:
                    self.after_scheduler.step()
            self._last_lr = self.after_scheduler.get_last_lr()
            self.last_epoch += 1

class DecayingCosineAnnealingWarmRestarts(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, T_0, T_mult=1, eta_min=0.0, cycle_decay=1.0, last_epoch=-1):
        self.T_0 = T_0
        self.T_i = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.cycle_decay = cycle_decay
        self.T_cur = -1
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.T_cur < 0:
            return [group["lr"] for group in self.optimizer.param_groups]
        return [
            self.eta_min + (base_lr - self.eta_min) * (1 + math.cos(math.pi * self.T_cur / max(1, self.T_i))) / 2.0
            for base_lr in self.base_lrs
        ]

    def step(self, epoch=None):
        if epoch is None:
            if self.T_cur < 0:
                self.T_cur = 0
            else:
                self.T_cur += 1
                if self.T_cur >= self.T_i:
                    self.T_cur = 0
                    self.T_i = int(self.T_i * self.T_mult)
                    if self.cycle_decay != 1.0:
                        self.base_lrs = [base_lr * self.cycle_decay for base_lr in self.base_lrs]
            self.last_epoch += 1
        else:
            if epoch < 0:
                epoch = 0
            if epoch == 0:
                self.T_i = self.T_0
                self.T_cur = 0
            else:
                T_i = self.T_0
                T_cur = epoch
                while T_cur >= T_i:
                    T_cur -= T_i
                    T_i = int(T_i * self.T_mult)
                    if self.cycle_decay != 1.0:
                        self.base_lrs = [base_lr * self.cycle_decay for base_lr in self.base_lrs]
                self.T_i = T_i
                self.T_cur = T_cur
            self.last_epoch = epoch
        self._last_lr = self.get_lr()
        for param_group, lr in zip(self.optimizer.param_groups, self._last_lr):
            param_group["lr"] = lr



class MonotonicCosineHoldScheduler(torch.optim.lr_scheduler._LRScheduler):
    """Cosine decay without restart, followed by a constant floor.

    ``decay_steps`` counts outer scheduler steps.  The learning rate decays
    monotonically from the optimizer's initial LR to ``eta_min`` and then
    remains at that floor for all later steps.
    """
    def __init__(self, optimizer, decay_steps, eta_min=0.0, last_epoch=-1):
        self.decay_steps = max(1, int(decay_steps))
        self.eta_min = float(eta_min)
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        t = max(0, int(self.last_epoch))
        progress = min(t, self.decay_steps) / float(self.decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            self.eta_min + (base_lr - self.eta_min) * cosine
            for base_lr in self.base_lrs
        ]

class WarmupStableDecayScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, total_steps, warmup_steps=0, max_lr=1e-3, min_lr=1e-4, decay_ratio=0.1, base_lr=1e-6, last_epoch=-1):
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.decay_ratio = decay_ratio
        self.base_lr = base_lr
        self.decay_steps = max(1, int(self.total_steps * self.decay_ratio))
        if self.warmup_steps + self.decay_steps > self.total_steps:
            self.decay_steps = max(1, self.total_steps - self.warmup_steps)
        self.stable_steps = max(0, self.total_steps - self.warmup_steps - self.decay_steps)
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        t = self.last_epoch
        if t < 0:
            return [group["lr"] for group in self.optimizer.param_groups]
        if t < self.warmup_steps and self.warmup_steps > 0:
            return [
                self.base_lr + (self.max_lr - self.base_lr) * (t + 1) / float(self.warmup_steps)
                for _ in self.optimizer.param_groups
            ]
        stable_start = self.warmup_steps
        stable_end = self.warmup_steps + self.stable_steps
        if t < stable_end:
            return [self.max_lr for _ in self.optimizer.param_groups]
        decay_start = stable_end
        decay_t = t - decay_start
        if self.decay_steps <= 1:
            lr_value = self.min_lr
        else:
            clamped_decay_t = min(decay_t, self.decay_steps - 1)
            progress = clamped_decay_t / float(max(1, self.decay_steps - 1))
            inv_lr = progress * (1.0 / self.min_lr) + (1.0 - progress) * (1.0 / self.max_lr)
            lr_value = 1.0 / inv_lr
        if t >= self.warmup_steps + self.stable_steps + self.decay_steps:
            lr_value = self.min_lr
        return [lr_value for _ in self.optimizer.param_groups]

def get_scheduler(optimizer, scheduler_type, total_steps, steps_per_epoch=None, epochs=None, warmup_steps=0, max_lr=1e-3, base_lr=1e-6, **kwargs):
    if scheduler_type == "cosine_warmup" and transformers_available:
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
    if scheduler_type == "onecycle":
        main_scheduler = OneCycleLR(
            optimizer,
            max_lr=max_lr,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            pct_start=0.001,
            anneal_strategy='cos',
            div_factor=kwargs.get("div_factor", 25.0),
            final_div_factor=kwargs.get("final_div_factor", 1e4)
        )
    elif scheduler_type == "cosine":
        main_scheduler = DecayingCosineAnnealingWarmRestarts(
            optimizer,
            T_0=kwargs.get("T_0", 1000),
            T_mult=kwargs.get("T_mult",  2),
            eta_min=kwargs.get("eta_min", 1e-7),
            cycle_decay=kwargs.get("cycle_decay", 0.9)
        )
    elif scheduler_type in {"cosine_hold", "cosine_no_restart"}:
        main_scheduler = MonotonicCosineHoldScheduler(
            optimizer,
            decay_steps=kwargs.get("cosine_decay_steps", total_steps),
            eta_min=kwargs.get("eta_min", 1e-7),
        )
    elif scheduler_type == "wsd_s" or scheduler_type == "wsd":
        total_for_schedule = epochs if epochs is not None else total_steps
        decay_ratio = kwargs.get("decay_ratio", 0.1)
        min_lr = kwargs.get("wsd_min_lr", kwargs.get("eta_min", max_lr * 0.1))
        main_scheduler = WarmupStableDecayScheduler(
            optimizer,
            total_steps=total_for_schedule,
            warmup_steps=warmup_steps,
            max_lr=max_lr,
            min_lr=min_lr,
            decay_ratio=decay_ratio,
            base_lr=base_lr,
        )
    elif scheduler_type == "plateau":
        main_scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=kwargs.get("factor", 0.5),
            patience=kwargs.get("patience", 10),
            threshold=kwargs.get("threshold", 1e-4),
            cooldown=kwargs.get("cooldown", 0),
            min_lr=kwargs.get("min_lr", 1e-6)
        )
    elif scheduler_type == "lambda":
        main_scheduler = LambdaLR(optimizer, lr_lambda=kwargs.get("lr_lambda", lambda epoch: 1.0))
    else:
        raise ValueError(f"Unknown scheduler_type: {scheduler_type}")
    if warmup_steps > 0 and scheduler_type not in ("wsd_s", "wsd"):
        return WarmupThenScheduler(optimizer, warmup_steps, main_scheduler, base_lr=base_lr, max_lr=max_lr)
    else:
        return main_scheduler