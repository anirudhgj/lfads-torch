"""Re-export from expts/lfads_utils so that scripts in expts/ can import via
'from scripts.lfads_utils import ...' (project root must be on sys.path)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expts"))

from lfads_utils import (  # noqa: F401, F403
    CKPT_PATH,
    COLORS,
    CONDITION_NAMES,
    CONFIGS_DIR,
    DATA_PATH,
    DEVICE,
    LABELS,
    N_CONDITIONS,
    N_PER_COND,
    extract_ic_and_r2,
    load_model_and_dataloader,
    reconstruct_with_ic,
)
