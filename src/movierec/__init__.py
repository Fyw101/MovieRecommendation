"""MovieRecommendation: MovieLens 混合电影推荐系统。"""

from .config import DEFAULTS, Settings
from .content import ContentModel
from .dataset import Dataset, load_dataset, random_split, temporal_split
from .hybrid import RecommenderEngine

__version__ = "0.1.0"

__all__ = [
    "ContentModel",
    "DEFAULTS",
    "Dataset",
    "RecommenderEngine",
    "Settings",
    "__version__",
    "load_dataset",
    "random_split",
    "temporal_split",
]
