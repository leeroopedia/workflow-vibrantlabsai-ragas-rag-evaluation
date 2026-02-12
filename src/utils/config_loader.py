"""
Load and validate YAML configuration files for the evaluation workflow.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary of configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file is not valid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    logger.info("Loaded configuration from %s", config_path)
    return config


def get_nested(config: Dict[str, Any], key: str, default: Any = None) -> Any:
    """Get a nested configuration value using dot-notation.

    Args:
        config: Configuration dictionary.
        key: Dot-separated key path (e.g., "llm.model").
        default: Default value if key not found.

    Returns:
        The configuration value, or default if not found.
    """
    keys = key.split(".")
    value = config
    for k in keys:
        if isinstance(value, dict) and k in value:
            value = value[k]
        else:
            return default
    return value
