import sys
from pathlib import Path

# Python only knows where to find a module if its folder is in sys.path
# (Python's search path). This adds the models/ folder so `autoencoder`,
# `isolationforest`, `rulechecker`, etc. can be imported directly, no
# matter how this script is launched.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / 'models'
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))
