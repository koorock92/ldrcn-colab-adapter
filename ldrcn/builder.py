"""BasicSR-style network options without a BasicSR registry/dependency."""

from collections.abc import Mapping
from typing import Any

from .config import LDRCNConfig
from .model import LDRCN


def build_network(options: Mapping[str, Any]) -> LDRCN:
    """Build from a ``network_g`` mapping without mutating experiment options.

    Unknown settings fail rather than silently changing an experiment.
    The explicit dispatch is intentionally small; add new model types here
    when there is an actual second architecture to support.
    """
    network_options = dict(options)
    network_type = network_options.pop("type", "LDRCN")
    if network_type != "LDRCN":
        raise ValueError(f"Unsupported network type: {network_type!r}")
    if "fusion_channels" in network_options:
        network_options["fusion_channels"] = tuple(network_options["fusion_channels"])
    return LDRCN(LDRCNConfig(**network_options))
