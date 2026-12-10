import os
import warnings

from .config import cache_dir

os.environ.setdefault("GMT_USERDIR", os.path.join(cache_dir, "gmt"))

from .grace_collection import GRACECollection
from .grace_collection_grid import GRACECollectionGrid, grace_grid2mean
from .grace_collection_sh import GRACECollectionSH
from .grace_sh_file import GRACESHFile

del grace_sh_file
del grace_collection
del grace_collection_sh
del grace_collection_grid

warnings.filterwarnings("ignore")

# Version of the pyGFOToolbox package
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "VERSION")) as version_file:
    __version__ = version_file.read().strip()

__all__ = [
    "GRACESHFile",
    "GRACECollection",
    "GRACECollectionSH",
    "GRACECollectionGrid",
    "grace_grid2mean",
]
