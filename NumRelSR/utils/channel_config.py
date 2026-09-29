"""Resolve the three-layer channel layout used by AIxNR-Pathfinder.

The framework distinguishes three independent channel sets:

1. full-state channels: the complete NR state carried by the dataset/HDF5;
2. network-input channels: variables visible to the CNN as conditioning context;
3. trainable-correction channels: variables for which the CNN is allowed to
   predict a learned residual correction.

The full state is always preserved externally.  The model gathers the visible
subset before the CNN head and scatters the compact correction back into the
full state after the CNN tail.

Name-based configuration is preferred because it is much harder to misread
than raw integer channel indices.  Legacy integer keys remain supported.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from NumRelSR.utils.hdf5_io import get_var_index, get_var_names


def _unique_preserve_order(values: Sequence[int]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for value in values:
        ivalue = int(value)
        if ivalue not in seen:
            seen.add(ivalue)
            out.append(ivalue)
    return out


def _parse_names(value: Any, *, key: str) -> list[str] | None | str:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() == "all":
            return "all"
        if stripped == "":
            return []
        # A single variable name is accepted for convenience.
        return [stripped]
    if not isinstance(value, Sequence):
        raise TypeError(f"{key} must be a sequence of variable names, 'all', or null")
    return [str(v).strip() for v in value if str(v).strip()]


def _parse_indices(value: Any, *, key: str) -> list[int] | None | str:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() == "all":
            return "all"
        raise TypeError(f"{key} must be a sequence of integer indices, 'all', or null")
    if not isinstance(value, Sequence):
        raise TypeError(f"{key} must be a sequence of integer indices, 'all', or null")
    return _unique_preserve_order([int(v) for v in value])


def _indices_from_names(
        names: list[str] | str | None,
        *,
        variable_set: str,
        num_channels: int,
        key: str,
) -> list[int] | None:
    if names is None:
        return None
    if names == "all":
        return list(range(int(num_channels)))

    registry = get_var_index(variable_set)
    idx: list[int] = []
    for name in names:
        if name not in registry:
            raise KeyError(
                f"Unknown variable {name!r} in {key} for variable_set={variable_set!r}. "
                f"Known variables: {get_var_names(variable_set)}"
            )
        channel = int(registry[name])
        if channel >= int(num_channels):
            raise IndexError(
                f"Variable {name!r} maps to channel {channel}, outside num_channels={num_channels}."
            )
        idx.append(channel)
    return _unique_preserve_order(idx)


def _validate_indices(indices: list[int] | str | None, *, num_channels: int, key: str) -> list[int] | None:
    if indices is None:
        return None
    if indices == "all":
        return list(range(int(num_channels)))
    bad = [int(i) for i in indices if int(i) < 0 or int(i) >= int(num_channels)]
    if bad:
        raise IndexError(
            f"{key} contains out-of-range entries {bad} for num_channels={num_channels}."
        )
    return _unique_preserve_order([int(i) for i in indices])


def _resolve_dual_spec(
        *,
        names_value: Any,
        indices_value: Any,
        names_key: str,
        indices_key: str,
        variable_set: str,
        num_channels: int,
        default: list[int] | None,
) -> list[int]:
    names = _parse_names(names_value, key=names_key)
    indices = _parse_indices(indices_value, key=indices_key)

    from_names = _indices_from_names(
        names,
        variable_set=variable_set,
        num_channels=num_channels,
        key=names_key,
    )
    from_indices = _validate_indices(indices, num_channels=num_channels, key=indices_key)

    if from_names is not None and from_indices is not None and from_names != from_indices:
        raise ValueError(
            f"Conflicting channel specifications: {names_key} resolves to {from_names}, "
            f"but {indices_key} is {from_indices}. Keep only one form or make them agree."
        )

    resolved = from_names if from_names is not None else from_indices
    if resolved is None:
        resolved = list(default) if default is not None else []
    return list(resolved)


def channel_names_from_indices(
        indices: Sequence[int],
        *,
        variable_set: str,
        num_channels: int,
) -> list[str]:
    names = get_var_names(variable_set)
    if int(num_channels) > len(names):
        raise ValueError(
            f"num_channels={num_channels} exceeds the registry size {len(names)} "
            f"for variable_set={variable_set!r}."
        )
    return [names[int(i)] for i in indices]


def configure_channel_layers(config: dict, *, variable_set: str, num_channels: int) -> dict:
    """Resolve and validate the three-layer channel configuration in-place.

    Preferred YAML keys
    -------------------
    network_input_variables:
        Variables visible to the CNN.  Default: all full-state channels.
    trainable_correction_variables:
        Variables for which the CNN may predict a correction.  If present,
        selected-variable training is enabled by default.
    compact_trainable_tail:
        If true, the CNN tail emits only trainable-correction channels.  This
        should normally be true for the three-layer architecture.
    require_trainable_channels_visible:
        If true (recommended), every corrected variable must also be visible to
        the network input.

    Legacy keys ``network_input_channel_indices`` and
    ``train_variable_channel_indices`` are accepted and normalized.
    """
    variable_set = str(variable_set).strip().lower()
    num_channels = int(num_channels)

    registry_names = get_var_names(variable_set)
    if num_channels <= 0:
        raise ValueError(f"num_channels must be positive, got {num_channels}")
    if num_channels > len(registry_names):
        raise ValueError(
            f"num_channels={num_channels} exceeds registry size {len(registry_names)} "
            f"for variable_set={variable_set!r}."
        )

    full_indices = list(range(num_channels))
    full_names = registry_names[:num_channels]

    network_indices = _resolve_dual_spec(
        names_value=config.get("network_input_variables", None),
        indices_value=config.get("network_input_channel_indices", None),
        names_key="network_input_variables",
        indices_key="network_input_channel_indices",
        variable_set=variable_set,
        num_channels=num_channels,
        default=full_indices,
    )
    if len(network_indices) == 0:
        raise ValueError("network input channel set must be non-empty")

    correction_names_present = config.get("trainable_correction_variables", None) is not None
    correction_indices_present = config.get("train_variable_channel_indices", None) is not None
    selected_default = correction_names_present or correction_indices_present
    selected_enabled = bool(config.get("enable_train_selected_vars", selected_default))

    if selected_enabled:
        correction_indices = _resolve_dual_spec(
            names_value=config.get("trainable_correction_variables", None),
            indices_value=config.get("train_variable_channel_indices", None),
            names_key="trainable_correction_variables",
            indices_key="train_variable_channel_indices",
            variable_set=variable_set,
            num_channels=num_channels,
            default=None,
        )
        if len(correction_indices) == 0:
            raise ValueError(
                "enable_train_selected_vars=true, but no trainable correction channels were specified."
            )
    else:
        correction_indices = full_indices

    require_visible = bool(config.get("require_trainable_channels_visible", False))
    missing_visible = [i for i in correction_indices if i not in set(network_indices)]
    if require_visible and missing_visible:
        missing_names = channel_names_from_indices(
            missing_visible,
            variable_set=variable_set,
            num_channels=num_channels,
        )
        raise ValueError(
            "Some trainable-correction channels are hidden from the network input: "
            f"indices={missing_visible}, names={missing_names}. Either add them to "
            "network_input_variables or set require_trainable_channels_visible=false."
        )

    # New-style three-layer configs default to a compact output tail, while
    # explicit legacy settings remain authoritative for backward compatibility.
    new_style_present = (
            config.get("network_input_variables", None) is not None
            or config.get("trainable_correction_variables", None) is not None
    )
    if "compact_trainable_tail" not in config:
        config["compact_trainable_tail"] = bool(selected_enabled and new_style_present)

    config["enable_train_selected_vars"] = selected_enabled
    config["full_state_channel_indices"] = full_indices
    config["full_state_variables"] = list(full_names)
    config["network_input_channel_indices"] = list(network_indices)
    config["network_input_variables"] = channel_names_from_indices(
        network_indices,
        variable_set=variable_set,
        num_channels=num_channels,
    )
    config["trainable_correction_channel_indices"] = list(correction_indices)
    config["trainable_correction_variables"] = channel_names_from_indices(
        correction_indices,
        variable_set=variable_set,
        num_channels=num_channels,
    )

    # Preserve the old downstream convention: None means every channel may
    # differ; otherwise this is the selected correction subset.
    config["train_variable_channel_indices"] = (
        list(correction_indices) if selected_enabled else None
    )

    config["num_full_state_channels"] = len(full_indices)
    config["num_network_input_channels"] = len(network_indices)
    config["num_trainable_correction_channels"] = len(correction_indices)
    return config


def format_channel_layer_summary(config: dict) -> str:
    return (
        "full="
        f"{config.get('num_full_state_channels')} {config.get('full_state_variables')}\n"
        "visible="
        f"{config.get('num_network_input_channels')} {config.get('network_input_variables')}\n"
        "correction="
        f"{config.get('num_trainable_correction_channels')} "
        f"{config.get('trainable_correction_variables')}"
    )
