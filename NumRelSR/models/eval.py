"""Evaluation helpers for NumRelSR models.

Utilities to compute physics-based (constraint) losses over datasets and
report aggregated metrics for checkpoints.
"""

import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from tqdm import tqdm
import numpy as np
from .sr3dnet import SuperResolution3DNet
from .mask import create_mask
from NumRelSR.losses import Hamiltonian_loss, Hamiltonian_and_momentum_loss, Hamiltonian_and_momentum_loss_boundary_condition
from gr_core.GeneralRelativity_IC.Utils import get_box_format

def check_performance(
        net: torch.nn.Module,
        datafolder: str,
        config: dict,
        batchsize: int = 50,
) -> tuple:
    res_level = config["res_level"]
    downsample = config["downsample"]
    factor = config["factor"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    base_resolution = float(config.get("base_resolution", 32.0))
    oneoverdx = (base_resolution * 2 ** res_level) / 512.0 * float(factor) / float(downsample)
    print(f"dx {1.0 / oneoverdx}")

    # Match the training loss configuration: the new Hamiltonian_and_momentum_loss
    # implementation only supports mode='improvement'. For evaluation we reuse the
    # same weights so that reported metrics are comparable to training.
    data_weight = config.get("data_weight", 0.0)
    rel_weight = config.get("rel_weight", 1.0)
    abs_weight = config.get("abs_weight", 0.0)
    alpha_improve = config.get("alpha_improve", 1e-2)
    mom_alpha_improve = config.get("mom_alpha_improve", 1e-1)
    mom_improve_weight = config.get("mom_improve_weight", 1.0)

    my_loss = Hamiltonian_and_momentum_loss(
        oneoverdx,
        precision=torch.float64,
        mode="improvement",
        data_weight=data_weight,
        rel_weight=rel_weight,
        abs_weight=abs_weight,
        alpha_improve=alpha_improve,
        mom_alpha_improve=mom_alpha_improve,
        mom_improve_weight=mom_improve_weight,
        constraint_objective=config.get("constraint_objective", "legacy"),
        constraint_smoothmax_tau=float(config.get("constraint_smoothmax_tau", 0.20)),
        constraint_ratio_eps=float(config.get("constraint_ratio_eps", 1e-30)),
        train_channel_indices=config.get("train_variable_channel_indices", None),
        data_charbonnier_eps=float(config.get("data_charbonnier_eps", 1e-8)),
    )
    num_vars = 25
    dataX = get_box_format(datafolder, num_vars)
    # dataX: (box, 25, 16, 16, 16)
    dataX = dataX.permute(0, 1, 2, 3, 4)  # No change, just for clarity
    dataset = TensorDataset(dataX)
    data_loader = DataLoader(
        dataset=dataset,
        batch_size=batchsize,
        shuffle=False,
        pin_memory=False,
        num_workers=0,
    )
    net.to(device, dtype=torch.double)
    net.eval()
    print("Evaluating model")
    total_loss_val = 0.0
    interp_val = 0.0
    with torch.no_grad():
        for (y_val_batch,) in tqdm(data_loader):
            y_val_batch = y_val_batch.to(device, dtype=torch.double)
            X_val_batch = y_val_batch[
                          :, :, ::downsample, ::downsample, ::downsample
                          ].clone()
            y_val_pred, y_val_interp = net(X_val_batch)
            # Use y_val_batch as target (not y_val_interp)
            loss_val, *_ = my_loss(y_val_pred, y_val_batch)
            total_loss_val += loss_val.item()
            # Interp loss: y_val_interp as output, y_val_batch as target
            interp_val += my_loss(y_val_interp, y_val_batch)[0].item()
    return total_loss_val, interp_val

def calculate_test_loss(
        net: torch.nn.Module, config: dict, name: str
) -> dict:
    train_ratio = config["train_ratio"]
    res_level = config["res_level"]
    filenamesX = config["filenamesX"].format(res_level=res_level)
    downsample = config["downsample"]
    factor = config["factor"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    base_resolution = float(config.get("base_resolution", 32.0))
    oneoverdx = (base_resolution * 2 ** res_level) / 512.0 * float(factor) / float(downsample)
    print(f"dx {1.0 / oneoverdx}")

    # Reuse the same hyperparameters as training for Ham+Mom evaluation in
    # improvement mode.
    data_weight = config.get("data_weight", 0.0)
    rel_weight = config.get("rel_weight", 1.0)
    abs_weight = config.get("abs_weight", 0.0)
    alpha_improve = config.get("alpha_improve", 1e-2)
    mom_alpha_improve = config.get("mom_alpha_improve", 1e-1)
    mom_improve_weight = config.get("mom_improve_weight", 1.0)

    if config["loss"] == "Ham":
        my_loss = Hamiltonian_loss(oneoverdx)
    elif config["loss"] == "Ham_mom":
        my_loss = Hamiltonian_and_momentum_loss(
            oneoverdx,
            precision=torch.float64,
            mode="improvement",
            data_weight=data_weight,
            rel_weight=rel_weight,
            abs_weight=abs_weight,
            alpha_improve=alpha_improve,
            mom_alpha_improve=mom_alpha_improve,
            mom_improve_weight=mom_improve_weight,
            constraint_objective=config.get("constraint_objective", "legacy"),
            constraint_smoothmax_tau=float(config.get("constraint_smoothmax_tau", 0.20)),
            constraint_ratio_eps=float(config.get("constraint_ratio_eps", 1e-30)),
            train_channel_indices=config.get("train_variable_channel_indices", None),
            data_charbonnier_eps=float(config.get("data_charbonnier_eps", 1e-8)),
        )
    elif config["loss"] == "Ham_mom_boundary_simple":
        my_loss = Hamiltonian_and_momentum_loss_boundary_condition(oneoverdx)
    elif config["loss"] == "L1":
        my_loss = torch.nn.L1Loss()
    L1Loss = torch.nn.L1Loss()
    # Baseline Ham/Mom magnitude used for reporting: only the absolute
    # constraint term is active here (no data/relative components).
    ham_loss = Hamiltonian_and_momentum_loss(
        oneoverdx,
        precision=torch.float64,
        mode="improvement",
        data_weight=0.0,
        rel_weight=0.0,
        abs_weight=1.0,
        constraint_objective="legacy",
    )
    num_varsX = 25
    dataX = get_box_format(filenamesX, num_varsX)
    # dataX: (box, 25, 16, 16, 16)
    num_samples = len(dataX)
    num_train = int(train_ratio * num_samples)
    num_test = num_samples - num_train
    input_tensor = torch.randn(
        1,
        dataX.shape[1],
        dataX.shape[2] // downsample,
        dataX.shape[3] // downsample,
        dataX.shape[4] // downsample,
        ).to(
        torch.double
    )
    output_tensor, _ = net(input_tensor)
    diff = (dataX.shape[-2] - output_tensor.shape[-1]) // 2
    dataX = dataX.permute(0, 1, 2, 3, 4)  # No change, just for clarity
    dataset = TensorDataset(dataX)
    train_dataset, test_dataset = random_split(
        dataset, [num_train, num_test], generator=torch.Generator().manual_seed(3)
    )
    batch_size = config["batch_size"]
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    net.to(device, dtype=torch.double)
    with torch.no_grad():
        net.eval()
        total_loss_val = 0.0
        interp_val = 0.0
        L1Loss_val = 0.0
        L1Loss_val_interp = 0.0
        loss_hard_base = 0.0
        Ham_loss = 0.0
        Ham_loss_interp = 0.0
        for (y_val_batch,) in test_loader:
            y_val_batch = y_val_batch.to(device, dtype=torch.double)
            X_val_batch = y_val_batch[
                          :, :, ::downsample, ::downsample, ::downsample
                          ].clone()
            if diff != 0:
                y_val_batch = y_val_batch[
                              :,
                              :25,
                              diff - 1: -diff - 1,
                              diff - 1: -diff - 1,
                              diff - 1: -diff - 1,
                              ]
            y_val_pred, y_val_interp = net(X_val_batch)
            # Use y_val_batch as target (not y_val_interp)
            loss_val = my_loss(y_val_pred, y_val_batch)[0]
            total_loss_val += loss_val.item()
            # Interp loss: y_val_interp as output, y_val_batch as target
            interp_val += my_loss(y_val_interp, y_val_batch)[0].item()
            if downsample == factor:
                L1Loss_val += L1Loss(
                    y_val_pred[:, 0, :, :, :], y_val_batch[:, 0, :, :, :]
                )
                L1Loss_val_interp += L1Loss(
                    y_val_interp[:, 0, :, :, :], y_val_batch[:, 0, :, :, :]
                )
                # Baseline Ham/Mom magnitude on the true data and on
                # interpolation/prediction. The new improvement-mode loss
                # requires a non-empty target tensor, so we pass the same
                # tensor as both output and target. Only the absolute
                # constraint term contributes because rel/data weights are 0.
                loss_hard_base += ham_loss(y_val_batch, y_val_batch)[0]
                if config["loss"] == "L1":
                    Ham_loss_interp += ham_loss(y_val_interp, y_val_interp)[0]
                    Ham_loss += ham_loss(y_val_pred, y_val_pred)[0]
        N = len(test_loader)
        metrics = {
            "config_name": name,
            "total_loss_val": total_loss_val / N,
            "interp_val": interp_val / N,
            "L1Loss_val": L1Loss_val / N,
            "L1Loss_val_interp": L1Loss_val_interp / N,
            "loss_hard_base": loss_hard_base / N,
            "Ham_loss": Ham_loss / N,
            "Ham_loss_interp": Ham_loss_interp / N,
        }
    return metrics 