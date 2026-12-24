"""revcast: revenue analytics, demand forecasting and inventory planning, with an AI copilot."""

import logging
import os

# Library defaults that are noisy or phone home; set before MLflow or Prophet are imported.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
logging.getLogger("prophet.plot").setLevel(logging.CRITICAL)  # "plotly not installed": we don't use it

__version__ = "1.0.0"
