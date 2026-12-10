"""Load and inspect resolved ShopTune Hydra configurations.

This module defines the shared configuration loader for later training, data,
evaluation, and serving stages. It accepts Hydra command-line-style overrides
and returns the fully resolved OmegaConf configuration.

Inputs:
    Optional Hydra override strings such as ``mode=full``.

Outputs:
    An OmegaConf ``DictConfig`` containing the merged configuration.
"""

from collections.abc import Sequence
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf


def get_config_dir() -> Path:
    """Return the absolute path to the project's Hydra configuration directory.

    Args:
        None.

    Returns:
        The absolute path to ``configs/``.

    Raises:
        None.

    Example:
        >>> get_config_dir().name
        'configs'
    """
    return Path(__file__).resolve().parents[3] / "configs"


def load_config(overrides: Sequence[str] | None = None) -> DictConfig:
    """Compose the root Hydra config and apply command-line-style overrides.

    Args:
        overrides: Optional Hydra overrides, for example ``["mode=full"]``.

    Returns:
        The resolved configuration as an OmegaConf ``DictConfig``.

    Raises:
        hydra.errors.HydraException: If configuration composition fails.

    Example:
        >>> isinstance(load_config(["mode=smoke"]), DictConfig)
        True
    """
    config_dir = get_config_dir()
    with initialize_config_dir(
        version_base=None,
        config_dir=str(config_dir),
    ):
        return compose(
            config_name="config",
            overrides=list(overrides or []),
        )


def print_config(config: DictConfig) -> None:
    """Print a resolved Hydra configuration as YAML.

    Args:
        config: The resolved configuration to print.

    Returns:
        None.

    Raises:
        None.

    Example:
        >>> print_config(load_config(["mode=smoke"]))
    """
    print(OmegaConf.to_yaml(config))
