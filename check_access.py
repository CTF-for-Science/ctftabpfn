"""Check the Prior Labs token and licence, then download the TabPFN v3.5 regressor.

Never prints the token. Set TABPFN_MODEL_CACHE_DIR to choose where weights go.
"""
import os

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TABPFN_NO_BROWSER", "1")

import numpy as np
from tabpfn import TabPFNRegressor
from tabpfn.browser_auth import get_cached_token
from tabpfn.constants import ModelVersion

if get_cached_token() is None:
    raise SystemExit("No token found in TABPFN_TOKEN or ~/.cache/tabpfn/auth_token")
x = np.linspace(0, 1, 64)[:, None]
model = TabPFNRegressor.create_default_for_version(ModelVersion.V3_5, device="cpu")
model.fit(x[:48], np.sin(6 * x[:48, 0]))
print("TabPFN v3.5 OK, prediction shape", model.predict(x[48:]).shape)
