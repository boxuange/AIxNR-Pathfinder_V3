"""Lightweight logging utilities (W&B, TensorBoard, plots).

This module centralizes boilerplate for initializing loggers and saving
training curves to disk. Plot functions are intentionally minimal.
"""

import wandb
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pylab as plt
import pandas as pd
import math

def init_wandb(config, folder_name):
    wandb.init(project="TorchGRTL", config=config, name=folder_name)
    wandb.config.update(config)

def init_tensorboard_writer(folder_name):
    return SummaryWriter(f"{folder_name}")

def plot_and_save_loss(steps_val, losses_train, losses_val, losses_val_interp, losses_Lgr_train, losses_Lgr_val, folder_name):
    plt.figure(figsize=(9, 6))
    plt.plot(steps_val, losses_train, label="Train")
    plt.plot(steps_val, losses_val, label="Val", linewidth=0.5)
    plt.plot(steps_val, losses_val_interp, label="baseline", linewidth=0.5)
    if len(losses_Lgr_train) == len(steps_val):
        plt.plot(steps_val, losses_Lgr_train, label="Lgr_train", linestyle='--')
    if len(losses_Lgr_val) == len(steps_val):
        plt.plot(steps_val, losses_Lgr_val, label="Lgr_val", linestyle='--')
    ax = plt.gca()
    if len(steps_val) > 0 and len(losses_train) > 0 and len(losses_val) > 0 and len(losses_val_interp) > 0:
        y_min = min(min(losses_train), min(losses_val), min(losses_val_interp))
        y_max = max(max(losses_train), max(losses_val), max(losses_val_interp))
        ax.set_ylim([y_min, y_max])
        ax.yaxis.set_major_locator(plt.MaxNLocator(20))
        ax.xaxis.set_major_locator(plt.MaxNLocator(20))
    plt.legend()
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.savefig(f"{folder_name}/training.png")
    plt.close()

def save_loss_history(steps_val, losses_train, losses_val, losses_val_interp, losses_Lgr_train, losses_Lgr_val, folder_name):
    def align_length(lst, target_len, fill_value=math.nan):
        # Ensure list
        lst = list(lst)
        if len(lst) >= target_len:
            return lst[:target_len]
        return lst + [fill_value] * (target_len - len(lst))
    
    target_len = len(steps_val)
    # If no steps were recorded, avoid writing an invalid CSV
    if target_len == 0:
        df_empty = pd.DataFrame({
            'step': [],
            'train_loss': [],
            'val_loss': [],
            'val_interp_loss': [],
            'Lgr_train': [],
            'Lgr_val': []
        })
        with open(f"{folder_name}/loss_history.csv", 'w') as f:
            df_empty.to_csv(f, index=False)
        return
    
    losses_train_al = align_length(losses_train, target_len)
    losses_val_al = align_length(losses_val, target_len)
    losses_val_interp_al = align_length(losses_val_interp, target_len)
    losses_Lgr_train_al = align_length(losses_Lgr_train, target_len)
    losses_Lgr_val_al = align_length(losses_Lgr_val, target_len)

    df_loss = pd.DataFrame({
        'step': list(steps_val)[:target_len],
        'train_loss': losses_train_al,
        'val_loss': losses_val_al,
        'val_interp_loss': losses_val_interp_al,
        'Lgr_train': losses_Lgr_train_al,
        'Lgr_val': losses_Lgr_val_al
    })
    with open(f"{folder_name}/loss_history.csv", 'w') as f:
        df_loss.to_csv(f, index=False) 