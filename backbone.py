"""Shared frozen TabPFN regressor for the Buildings variants."""

import os

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TABPFN_NO_BROWSER", "1")

BACKBONE_DEFAULTS = {
    "version": "v3.5",
    "n_estimators": "auto",
    "device": "auto",
    "seed": 0,
}


def make_regressor(settings, *, threads=None, memory_fraction=1, **overrides):
    """Make a regressor whose checkpoint stays in memory across context fits."""
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.base import ModelSpecs, initialize_tabpfn_model
    from tabpfn.constants import ModelVersion

    if threads is not None:
        torch.set_num_threads(threads)
    if memory_fraction < 1 and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(memory_fraction)

    class SharedSpecs(ModelSpecs):
        def __deepcopy__(self, memo):  # sklearn's clone would copy the weights
            return self

    device = settings["device"]
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    options = dict(
        n_estimators=settings["n_estimators"],
        random_state=settings["seed"],
        device=device,
        ignore_pretraining_limits=True,  # batched CPU inference can exceed the single-job defaults
    )
    options.update(overrides)
    model = TabPFNRegressor.create_default_for_version(ModelVersion(settings["version"]), **options)
    models, configs, criterion, inference = initialize_tabpfn_model(model.model_path, "regressor")
    model.model_path = SharedSpecs(models[0].to(device), configs[0], inference, criterion)
    return model
