"""World-model backbone registry.

Adding a new backbone
---------------------
1. Create ``src/models/world_models/<name>/`` with a module that exposes a
   ``WorldModel`` subclass of :class:`WorldModelBase` and a config dataclass.
2. Create ``config/world_model/<name>.yaml`` (see existing iris/swift yamls).
3. Run with ``python src/main.py world_model=<name>``.

No other file needs to change — the trainer instantiates via Hydra.
"""
from hydra.utils import get_class, instantiate
from omegaconf import DictConfig

from .base import WorldModelBase, WorldModelOutput

__all__ = ["WorldModelBase", "WorldModelOutput", "build_world_model"]


def build_world_model(cfg_world_model: DictConfig, obs_vocab_size: int, act_vocab_size: int) -> WorldModelBase:
    """Instantiate the backbone selected by ``cfg_world_model``.

    ``cfg_world_model`` is expected to have::

        backbone: models.world_models.<name>.WorldModel
        config:
          _target_: models.world_models.<name>.TransformerConfig
          ...hparams...
        optimizer: {...}  # optional, consumed by Trainer
    """
    wm_config = instantiate(cfg_world_model.config)
    backbone_cls = get_class(cfg_world_model.backbone)
    return backbone_cls(obs_vocab_size=obs_vocab_size, act_vocab_size=act_vocab_size, config=wm_config)
