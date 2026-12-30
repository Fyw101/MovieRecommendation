"""新用户 / 访客推荐：输入自己的观影记录与人口属性，不重训模型。

做法
----
1. **fold-in**：固定训练好的物品矩阵 Q，对这个用户显式解一次岭回归得到 p_u（等价于 ALS 里
   只更新一行），因此新用户和老用户走的是同一套 MF 打分逻辑；
2. **人群先验**：性别/年龄段/学历代理 查 demographics.DemographicPrior 得到「类型 log-lift」，
   作为独立一路参与融合（backoff 到更粗人群时粒度会变，接口里透出）；
3. **内容画像**：类型偏好 + 关键词 + 喜爱片子的内容向量；
4. ItemCF 与热度路照常复用；用户自己录入的新片通过 ExtendedCatalog 进入候选集。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Settings

GUEST_WEIGHTS = {
    "mf": 0.30,
    "item_cf": 0.28,
    "content": 0.20,
    "popularity": 0.07,
    "demographic": 0.15,
}


@dataclass
class GuestSession:
    visitor_id: int | None = None
    gender: str | None = None
    age_bucket: str | None = None
    education: str | None = None
    favorite_genres: list[str] = field(default_factory=list)
    keywords: str = ""
    ratings: list[tuple[int, float]] = field(default_factory=list)
    p_u: np.ndarray | None = None
    b_u: float = 0.0
    seed_positions: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    seed_weights: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    fold_in_support: int = 0
    prior_group: dict = field(default_factory=dict)

    @property
    def has_history(self) -> bool:
        return self.fold_in_support > 0 and self.p_u is not None


class GuestRecommender:
    def __init__(self, engine, prior=None, settings: Settings | None = None):
        self.engine = engine
        self.prior = prior
        self.settings = settings or Settings()

    # ------------------------------------------------------------------ 建会话
    def fold_in(self, ratings: list[tuple[int, float]], n_iter: int = 4, reg: float = 8.0) -> tuple[np.ndarray, float, int]:
        """固定 Q 解用户向量：min Σ(r - μ - b_u - b_i - p·q)² + λ‖p‖²。"""
        base = self.engine
        dims = base.mf.Q.shape[1]
        mu = base.mf.baseline.mu
        rows, targets, biases = [], [], []
        for movie_id, rating in ratings:
            pos = self._position(int(movie_id))
            if pos is None:
                continue
            rows.append(pos)
            targets.append(float(rating))
            biases.append(0.0 if pos >= base.catalog.n_base else float(base.mf.baseline.bi[pos]))
        if not rows:
            return np.zeros(dims, dtype=np.float64), 0.0, 0

        positions = np.asarray(rows, dtype=np.int64)
        values = np.asarray(targets, dtype=np.float64)
        item_bias = np.asarray(biases, dtype=np.float64)
        Q = self._item_matrix(positions)                     # (n, dims)
        p = np.zeros(dims, dtype=np.float64)
        b_u = 0.0
        for _ in range(n_iter):
            resid = values - mu - item_bias - Q @ p
            b_u = float(resid.sum() / (len(values) + 25.0))
            rhs = values - mu - b_u - item_bias
            p = np.linalg.solve(Q.T @ Q + reg * np.eye(dims), Q.T @ rhs)
        return p, b_u, len(values)

    def _position(self, movie_id: int) -> int | None:
        return self.engine.catalog.position(movie_id)

    def _item_matrix(self, positions: np.ndarray) -> np.ndarray:
        base = self.engine
        dims = base.mf.Q.shape[1]
        out = np.zeros((len(positions), dims), dtype=np.float64)
        for i, pos in enumerate(positions):
            pos = int(pos)
            if pos < base.catalog.n_base:
                out[i] = base.mf.Q[pos]
            else:
                custom = pos - base.catalog.n_base
                if custom < len(base.catalog.custom_q):
                    out[i] = base.catalog.custom_q[custom]
        return out

    def build_session(
        self,
        ratings=None,
        gender=None,
        age_bucket=None,
        education=None,
        favorite_genres=None,
        keywords="",
        visitor_id=None,
    ) -> GuestSession:
        base = self.engine
        ratings = [(int(m), float(r)) for m, r in (ratings or [])]
        p, b_u, support = self.fold_in(ratings)
        threshold = self.settings.relevance_threshold
        liked = [(pos, r) for (mid, r) in ratings if (pos := self._position(mid)) is not None and r >= threshold]
        if not liked and ratings:  # 全低分：退化成用最高分的几条做种子
            best = max(r for _, r in ratings)
            liked = [(pos, r) for (mid, r) in ratings if (pos := self._position(mid)) is not None and r >= best - 1e-9]
        positions = np.array([pos for pos, _ in liked], dtype=np.int64)
        mean_rating = float(np.mean([r for _, r in ratings])) if ratings else 3.5
        weights = np.array([max(r - mean_rating, 0.05) for _, r in liked], dtype=np.float64)
        session = GuestSession(
            visitor_id=visitor_id,
            gender=gender,
            age_bucket=age_bucket,
            education=education,
            favorite_genres=list(favorite_genres or []),
            keywords=keywords or "",
            ratings=ratings,
            p_u=p,
            b_u=b_u,
            seed_positions=positions,
            seed_weights=weights,
            fold_in_support=support,
        )
        if self.prior:
            session.prior_group = self.prior.describe(gender, age_bucket, education)
        return session

    # ------------------------------------------------------------------ 打分
    def component_scores(self, session: GuestSession) -> dict[str, np.ndarray]:
        base = self.engine
        catalog = base.catalog
        n_base = catalog.n_base
        bi = base.mf.baseline.bi
        scores: dict[str, np.ndarray] = {}

        mf = mu = base.mf.baseline.mu
        builtin = mf + session.b_u + bi + base.mf.Q @ session.p_u
        extra = np.array(
            [mf + session.b_u + float(q @ session.p_u) for q in catalog.custom_q], dtype=np.float64
        ) if catalog.custom_q else np.zeros(0)
        scores["mf"] = np.concatenate([builtin, extra])

        item_cf = np.zeros(catalog.n_total, dtype=np.float64)
        if session.seed_positions.size and base.item_cf is not None and base.item_cf.sim is not None:
            builtin_seeds = session.seed_positions[session.seed_positions < n_base]
            if builtin_seeds.size:
                from scipy import sparse

                # 必须用稀疏行向量：稠密数组 @ 稀疏矩阵 返回的是 ndarray，没有 .todense()
                weights = np.ones(builtin_seeds.size, dtype=np.float64)
                liked = sparse.csr_matrix(
                    (weights, (np.zeros(builtin_seeds.size, dtype=np.int64), builtin_seeds)),
                    shape=(1, n_base),
                )
                # 种子片在 ItemCF 邻居表上投票，与老用户走同一套逻辑
                item_cf[:n_base] = np.asarray((liked @ base.item_cf.sim).todense()).ravel()
        scores["item_cf"] = item_cf

        profile = base.content.scores_for_likes(session.seed_positions, session.seed_weights)
        if session.favorite_genres or session.keywords:
            manual = base.content.build_profile(
                genres=session.favorite_genres, keywords=session.keywords
            )
            norm = np.linalg.norm(manual)
            if norm > 0:
                manual_scores = base.content.profile_scores(manual)
                profile = profile + 0.6 * manual_scores
        scores["content"] = np.asarray(profile, dtype=np.float64)

        popularity = np.concatenate([bi, np.zeros(catalog.n_custom, dtype=np.float64)])
        scores["popularity"] = popularity

        if self.prior is not None:
            lifts = self.prior.to_vector(
                session.gender, session.age_bucket, session.education,
                base.genre_pos, len(base.genre_pos),
            )
            prior_scores = catalog.prior_scores(lifts)
            if prior_scores is not None:
                scores["demographic"] = np.asarray(prior_scores, dtype=np.float64)
        return scores

    def rank(
        self,
        session: GuestSession,
        k: int = 10,
        weights: dict[str, float] | None = None,
        cold_start_slots: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        from .hybrid import _zscore, apply_cold_start_quota

        catalog = self.engine.catalog
        comps = self.component_scores(session)
        weights = weights or GUEST_WEIGHTS
        mask = np.ones(self.engine.catalog.n_total, dtype=bool)
        for mid, _ in session.ratings:
            pos = self._position(mid)
            if pos is not None:
                mask[pos] = False
        blended = np.zeros(self.engine.catalog.n_total, dtype=np.float64)
        normalized: dict[str, np.ndarray] = {}
        for name, w in weights.items():
            raw = comps.get(name)
            if raw is None or w == 0:
                continue
            z = _zscore(np.asarray(raw, dtype=np.float64), mask)
            normalized[name] = z
            blended += w * z
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return idx, np.array([]), normalized
        take = min(k, idx.size)
        top = np.argpartition(-blended[idx], take - 1)[:take]
        top = top[np.argsort(-blended[idx][top])]
        chosen = apply_cold_start_quota(
            idx[top], blended, idx, int(cold_start_slots), catalog.n_base
        )
        order = np.argsort(-blended[chosen], kind="stable")
        chosen = chosen[order]
        return chosen, blended[chosen], normalized

    # ------------------------------------------------------------------ 输出
    def recommend(
        self,
        session: GuestSession,
        k: int = 10,
        weights: dict[str, float] | None = None,
        cold_start_slots: int = 0,
    ) -> list[dict]:
        base = self.engine
        idx, scores, _ = self.rank(
            session, k=k, weights=weights, cold_start_slots=cold_start_slots
        )
        out = []
        for rank_pos, (item, score) in enumerate(zip(idx, scores), start=1):
            info = base.catalog.info(int(item))
            if info is None:
                continue
            out.append(
                {
                    "rank": rank_pos,
                    **info,
                    "score": round(float(score), 4),
                    "rating_count": 0 if item >= base.catalog.n_base else int(base.item_count[int(item)]),
                    "mean_rating": (
                        None
                        if item >= base.catalog.n_base
                        else round(float(base.item_mean[int(item)]), 2)
                        if base.item_count[int(item)]
                        else None
                    ),
                    "cold_start": bool(item >= base.catalog.n_base),
                    "reasons": self.explain(session, int(item)),
                }
            )
        return out

    def explain(self, session: GuestSession, position: int, limit: int = 3) -> list[str]:
        base = self.engine
        catalog = base.catalog
        reasons: list[str] = []
        seeds = session.seed_positions
        seed_rating = {self._position(int(mid)): float(r) for mid, r in session.ratings}

        if position < catalog.n_base and base.item_cf.sim is not None and seeds.size:
            row = base.item_cf.sim.getrow(int(position))
            shared = [int(c) for c in row.indices if c in set(int(x) for x in seeds)]
            if shared:
                best = max(shared, key=lambda c: float(row.data[list(row.indices).index(c)]))
                title = self._title(best)
                star = seed_rating.get(best)
                reasons.append(
                    f"与你选的《{title}》"
                    + (f"({star:.1f}分)" if star else "")
                    + " 有大量共同评分者"
                )
        if position >= catalog.n_base:
            reasons.append("你录入的新片：无共现数据，按内容相似度近似召回")
        elif base.content is not None and seeds.size:
            nbrs, sims = base.content.similar(int(position), k=base.content.k)
            seed_set = {int(x) for x in seeds}
            hit = next(((int(n), float(s)) for n, s in zip(nbrs, sims) if int(n) in seed_set), None)
            if hit:
                reasons.append(f"内容与你选的《{self._title(hit[0])}》相似({hit[1]:.2f})")

        if session.favorite_genres:
            info = catalog.info(int(position)) or {}
            matched = [g for g in info.get("genres", []) if g in session.favorite_genres]
            if matched:
                reasons.append("命中你勾选的类型: " + " / ".join(matched[:3]))

        group = session.prior_group or {}
        positive = group.get("top_positive") or []
        info = catalog.info(int(position)) or {}
        if positive:
            lifted = {p["genre"]: p["lift"] for p in positive}
            hit = next((g for g in info.get("genres", []) if g in lifted), None)
            if hit:
                reasons.append(
                    f"同组人群({group.get('group_key', '-')}，n={group.get('group_support', 0)})"
                    f"更偏爱 {hit} (+{lifted[hit]:.2f})"
                )
        if not session.has_history and not reasons:
            reasons.append("尚无片单输入，当前给的是全库热门与类型先验结果")
        return reasons[:limit]

    def _title(self, position: int) -> str:
        info = self.engine.catalog.info(int(position))
        return info["title"] if info else f"movie #{position}"
