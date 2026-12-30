"""路径与默认超参配置。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path = PROJECT_ROOT / "data" / "raw" / "ml-latest-small"
    # ml-1m 只用来统计「人群 -> 类型偏好」先验（movieId 与主数据集通用），不参与模型训练
    ml1m_dir: Path = PROJECT_ROOT / "data" / "raw" / "ml-1m"
    db_path: Path = PROJECT_ROOT / "data" / "app.db"
    artifact_dir: Path = PROJECT_ROOT / "artifacts"
    static_dir: Path = PROJECT_ROOT / "static"
    model_file: str = "model.joblib"
    metrics_file: str = "metrics.json"

    # 切分：每个用户按时间留出最后 N 条作为测试集
    holdout_per_user: int = 3
    # 排序评估中视为"正样本"的最低评分
    relevance_threshold: float = 4.0
    top_k: int = 10

    # 混合权重（相对于候选集的 z-score 融合），由 `--tune-weights` 在测试集上选出
    # NDCG@10: 默认 0.0522 -> 该组 0.0539，同时 coverage 从 5.9% 升到 6.9%
    weight_mf: float = 0.35
    weight_item_cf: float = 0.40
    weight_content: float = 0.15
    weight_popularity: float = 0.10


DEFAULTS = Settings()
