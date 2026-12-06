"""
models/config_utils.py
----------------------
Pure-Python helpers shared by training and forecasting (no torch import), so
both sides interpret the YAML config and checkpoints the same way.
"""

# Checkpoint layout/numerics version written by train_aida_surrogate.py.
#   (missing) : checkpoints written before the Phase 3 numerics fixes
#   2         : 6 h forecast pairs [X(t-6h), X(t)] -> X(t+6h), no loss
#               de-normalization, topology-based pentagon handling.
CHECKPOINT_FORMAT_VERSION = 2

DEFAULT_NUM_LEVELS = 32


def resolve_num_levels(cfg: dict) -> int:
    """Return the number of vertical levels from a training config.

    ``model.num_levels`` is authoritative; ``mesh.num_levels`` is accepted as a
    legacy alias. A ValueError is raised if both are set and differ. Defaults
    to 32 when neither is given.
    """
    cfg = cfg or {}
    model_levels = (cfg.get("model") or {}).get("num_levels")
    mesh_levels = (cfg.get("mesh") or {}).get("num_levels")

    if model_levels is not None and mesh_levels is not None:
        if int(model_levels) != int(mesh_levels):
            raise ValueError(
                f"[ERROR] Config sets model.num_levels={model_levels} and "
                f"mesh.num_levels={mesh_levels}; they must agree. model.num_levels "
                "is authoritative (mesh.num_levels is a legacy alias) - remove one."
            )
        return int(model_levels)
    if model_levels is not None:
        return int(model_levels)
    if mesh_levels is not None:
        return int(mesh_levels)
    return DEFAULT_NUM_LEVELS
