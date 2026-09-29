"""Optional experiment tracking (Weights and Biases).

Import fails soft: `WandbLogger.disabled()` returns a no op instance when
wandb is not installed or `WANDB_API_KEY` is missing. All call sites are
safe to run without wandb configured.
"""
from claimroute.tracking.wandb_logger import WandbLogger  # noqa: F401
