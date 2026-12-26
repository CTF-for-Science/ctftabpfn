"""Dispatch Buildings configs to one of the two TabPFN variants."""

import yaml

from direct import NAME as DIRECT_NAME, DirectTabPFN
from tabpfn_ts import NAME as TS_NAME, TabPFNTS

MODELS = {DIRECT_NAME: DirectTabPFN, TS_NAME: TabPFNTS}


def model_class(config_path):
    with open(config_path, encoding="utf-8") as config:
        name = yaml.safe_load(config)["model"]["name"]
    if name not in MODELS:
        raise ValueError(f"Unknown Buildings model {name!r}. Choose one of {', '.join(MODELS)}.")
    return MODELS[name]
