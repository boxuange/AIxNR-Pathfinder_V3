"""Model I/O helpers for loading the latest checkpoint and config.

This utility scans a directory for a YAML config and the latest checkpoint
matching the pattern ``model_epoch_counter_XXXXXXXXXX_data_time_*.pth``.
It returns an initialized ``SuperResolution3DNet`` and the parsed config.
"""

import os
import re
import glob
import yaml
import torch
from .sr3dnet import SuperResolution3DNet
from NumRelSR.utils.channel_config import configure_channel_layers


def load_model(directory_path: str):
    pattern = r"model_epoch_counter_(\d+)_data_time_\d+\.pth"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoints = []

    yaml_files = glob.glob(os.path.join(directory_path, "*.yaml"))
    if yaml_files:
        config_file_path = yaml_files[0]
    else:
        raise FileNotFoundError("No YAML file found in the directory.")

    print(f"Config file path: {config_file_path}")

    if os.path.exists(config_file_path):
        with open(config_file_path, "r") as config_file:
            config = yaml.safe_load(config_file)
    else:
        raise FileNotFoundError(f"Config file not found at path: {config_file_path}")

    for filename in os.listdir(directory_path):
        match = re.match(pattern, filename)
        if match:
            index = int(match.group(1))
            checkpoints.append((index, filename))

    factor = config["factor"]
    scaling_factor = config["scaling_factor"]
    num_layers = config["num_layers"]
    hidden_channels = int(config.get("hidden_channels", 64))
    kernel_size = config["kernel_size"]
    padding = config["padding"]
    padding_mode = config.get("padding_mode", "zeros")
    nonlinearity = config["nonlinearity"]
    masking_percentage = config["masking_percentage"]
    mask_type = config["mask_type"]
    align_corners = config["align_corners"]
    norm_type = config.get("norm_type")
    norm_num_groups = config.get("norm_num_groups", 8)

    # ------------------------------------------------------
    # Variable/channel configuration
    # ------------------------------------------------------
    variable_set = str(config.get("variable_set", "gr")).strip().lower()
    if variable_set == "bosonstar":
        default_num_channels = 29
    else:
        default_num_channels = 25

    num_channels = int(config.get("num_channels", default_num_channels))
    config = configure_channel_layers(
        config, variable_set=variable_set, num_channels=num_channels
    )

    net = SuperResolution3DNet(
        factor,
        scaling_factor=scaling_factor,
        num_layers=num_layers,
        hidden_channels=hidden_channels,
        kernel_size=kernel_size,
        padding=padding,
        padding_mode=padding_mode,
        nonlinearity=nonlinearity,
        masking_percentage=masking_percentage,
        mask_type=mask_type,
        align_corners=align_corners,
        norm_type=norm_type,
        norm_num_groups=norm_num_groups,
        num_channels=num_channels,
        input_channel_indices=config.get("network_input_channel_indices", None),
        output_channel_indices=(
            config.get("trainable_correction_channel_indices", None)
            if bool(config.get("compact_trainable_tail", False))
               and bool(config.get("enable_train_selected_vars", True))
            else None
        ),
    ).to(torch.double)

    if checkpoints:
        largest_index_checkpoint = max(checkpoints, key=lambda x: x[0])
        largest_checkpoint_file = largest_index_checkpoint[1]
        print(largest_checkpoint_file)
    else:
        raise FileNotFoundError("No checkpoint files found.")

    path_to_largest_checkpoint_file = os.path.join(
        directory_path, largest_checkpoint_file
    )
    print(device)

    if os.path.exists(path_to_largest_checkpoint_file):
        checkpoint = torch.load(
            path_to_largest_checkpoint_file, map_location=torch.device(device)
        )
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        net.load_state_dict(state_dict)
        print(f"loaded model from {path_to_largest_checkpoint_file}")
    else:
        print(
            f"No restart or checkpoint file not found at path: "
            f"{path_to_largest_checkpoint_file}"
        )

    return net, config