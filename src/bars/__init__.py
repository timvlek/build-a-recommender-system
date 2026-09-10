from . import eda
from . import evaluation
from . import modelling
from . import model_selection
from . import recommenders
from . import styling
from . import types
from . import utils
from . import visualization

# Imported directly, bypassing model_selection's __init__, to avoid a circular import
# (these two modules import from bars.evaluation, which itself depends on bars.model_selection).
from .model_selection.cross_validate import cross_validate
from .model_selection.evaluate_models import evaluate_models

# Every submodule below defines its own __all__; 
# Collect them here so this file doesn't have to repeat every public name by hand.
_submodules = (
    eda,
    evaluation,
    modelling,
    model_selection,
    recommenders,
    styling,
    types,
    utils,
    visualization,
)

# Aggregate each submodule's public names into one flat list.
__all__ = [
    name
    for module in _submodules
    for name in module.__all__
]

# Add the two names imported directly above, since they aren't part
# of any submodule's __all__ (see the circular-import note above).
__all__.extend([
    "cross_validate",
    "evaluate_models",
])

# Bind every submodule's public names as attributes of this package,
# so e.g. `bars.RMSE` works without a matching explicit import above.
globals().update({
    name: getattr(module, name)
    for module in _submodules
    for name in module.__all__
})
