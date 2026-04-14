"""Back-compat shim.

Older modules import ``from models.world_model import WorldModel``. In the
unified layout the concrete class lives under ``models.world_models.<name>``
and is chosen at runtime via Hydra, so we re-export the abstract base class
here purely for type-annotation purposes.
"""
from .world_models.base import WorldModelBase as WorldModel
from .world_models.base import WorldModelOutput

__all__ = ["WorldModel", "WorldModelOutput"]
