from pathlib import Path
from beta_runtime import ModelPrior
_ENGINE = ModelPrior(Path(__file__).resolve().parent)
def predict(input, labeled=None):
    return _ENGINE.predict(input, labeled)
