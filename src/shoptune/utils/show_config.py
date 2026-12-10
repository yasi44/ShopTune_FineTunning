"""Print ShopTune's resolved Hydra configuration.

This module provides the command-line entry point for inspecting merged
configuration values. It passes module arguments directly to Hydra as
command-line-style overrides.

Inputs:
    Optional Hydra overrides, for example ``mode=full``.

Outputs:
    Resolved configuration YAML written to standard output.
"""

import sys

from shoptune.utils.config import load_config, print_config


def main() -> None:
    """Load and print the configuration selected by command-line overrides.

    Args:
        None.

    Returns:
        None.

    Raises:
        SystemExit: If Hydra cannot compose the requested configuration.

    Example:
        ``python -m shoptune.utils.show_config mode=full``
    """
    print_config(load_config(sys.argv[1:]))


if __name__ == "__main__":
    main()
