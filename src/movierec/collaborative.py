"""协同过滤：基线偏置、带偏置矩阵分解（ALS）、Item-based CF。"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def _group(order_source: np.ndarray, n: int):
    """返回按行索引分组后的稳定顺序与各组边界，避免逐行布尔筛选。"""
    idx = np.asarray(order_source)
    order = np.argsort(idx, kind="stable")
    sorted_idx = idx[order]
    starts = np.searchsorted(sorted_idx, np.arange(n), side="left")
    ends = np.searchsorted(sorted_idx, np.arange(n), side="right")
    return order, starts, ends


class GlobalMean:
    """最保守的 baseline：任何人任何电影都预测全集均值。"""

    def __init__(self, mu: float = 0.0):
        self.mu = float(mu)

    def fit(self, u: np.ndarray, i: np.ndarray, r: np.ndarray, **kwargs) -> "GlobalMean":
        self.mu = float(r.mean()) if len(r) else 0.0
        return self

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        return np.full(len(u), self.mu)


class BaselinePredictor:
    """r_hat = mu + b_u + b_i，偏置带收缩（damped），冷启动物品自动退回 mu + b_u。"""

    def __init__(self, reg: float = 25.0, iters: int = 6):
        self.reg = reg
        self.iters = iters
        self.mu = 0.0
        self.bu = np.zeros(0)
        self.bi = np.zeros(0)

    def fit(
        self,
        u: np.ndarray,
        i: np.ndarray,
        r: np.ndarray,
        n_users: int = 0,
        n_items: int = 0,
        **kwargs,
    ) -> "BaselinePredictor":
        n_users = n_users or int(u.max()) + 1
        n_items = n_items or int(i.max()) + 1
        self.mu = float(r.mean())
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_items)
        cnt_u = np.bincount(u, minlength=n_users).astype(float)
        cnt_i = np.bincount(i, minlength=n_items).astype(float)
        for _ in range(self.iters):
            self.bu = np.bincount(u, weights=r - self.mu - self.bi[i], minlength=n_users)
            self.bu /= cnt_u + self.reg
            self.bi = np.bincount(i, weights=r - self.mu - self.bu[u], minlength=n_items)
            self.bi /= cnt_i + self.reg
        return self

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        return self.mu + self.bu[u] + self.bi[i]


class BiasedMF:
    """显式反馈的带偏置矩阵分解，用 ALS 交替最小二阶求解。

    目标: sum (r_ui - mu - bu - bi - p_u . q_i)^2 + reg*(|p|^2+|q|^2) + reg_b*(bu^2+bi^2)
    """

    def __init__(
        self,
        n_factors: int = 32,
        reg: float = 6.0,
        bias_reg: float = 12.0,
        n_iter: int = 15,
        seed: int = 42,
    ):
        self.n_factors = n_factors
        self.reg = reg
        self.bias_reg = bias_reg
        self.n_iter = n_iter
        self.seed = seed
        self.baseline = BaselinePredictor(reg=bias_reg, iters=3)
        self.P = np.zeros((0, n_factors))
        self.Q = np.zeros((0, n_factors))

    def fit(
        self,
        u: np.ndarray,
        i: np.ndarray,
        r: np.ndarray,
        n_users: int = 0,
        n_items: int = 0,
        **kwargs,
    ) -> "BiasedMF":
        self.baseline.fit(u, i, r, n_users=n_users, n_items=n_items)
        n_users = self.baseline.bu.shape[0]
        n_items = self.baseline.bi.shape[0]
        rng = np.random.default_rng(self.seed)
        f = self.n_factors
        self.P = rng.normal(0.0, 0.05, size=(n_users, f))
        self.Q = rng.normal(0.0, 0.05, size=(n_items, f))

        u_order, u_start, u_end = _group(u, n_users)
        i_order, i_start, i_end = _group(i, n_items)
        mu = self.baseline.mu
        bu, bi = self.baseline.bu, self.baseline.bi
        eye = np.eye(f)

        for _ in range(self.n_iter):
            dot = np.einsum("ij,ij->i", self.P[u], self.Q[i])
            # 偏置闭式更新
            bu = np.bincount(u, weights=r - mu - bi[i] - dot, minlength=n_users)
            bu /= np.bincount(u, minlength=n_users) + self.bias_reg
            bi = np.bincount(i, weights=r - mu - bu[u] - dot, minlength=n_items)
            bi /= np.bincount(i, minlength=n_items) + self.bias_reg

            resid = r - mu - bu[u] - bi[i]
            for user in range(n_users):
                rows = u_order[u_start[user] : u_end[user]]
                if rows.size == 0:
                    continue
                Qi = self.Q[i[rows]]
                rhs = Qi.T @ resid[rows]
                self.P[user] = np.linalg.solve(Qi.T @ Qi + self.reg * eye, rhs)
            for item in range(n_items):
                rows = i_order[i_start[item] : i_end[item]]
                if rows.size == 0:
                    self.Q[item] = 0.0
                    continue
                Pu = self.P[u[rows]]
                rhs = Pu.T @ resid[rows]
                self.Q[item] = np.linalg.solve(Pu.T @ Pu + self.reg * eye, rhs)

        self.baseline.bu, self.baseline.bi = bu, bi
        self.train_rmse = self._train_rmse(u, i, r)
        return self

    def _train_rmse(self, u, i, r) -> float:
        err = self.predict(u, i) - r
        return float(np.sqrt(np.mean(err**2)))

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        return self.baseline.mu + self.baseline.bu[u] + self.baseline.bi[i] + np.einsum(
            "ij,ij->i", self.P[u], self.Q[i]
        )

    def rank_scores(self, user: int) -> np.ndarray:
        """全体物品的显式预测分，用于排序。"""
        return self.baseline.mu + self.baseline.bu[user] + self.baseline.bi + self.Q @ self.P[user]


def _topk_per_row(mat: sparse.csr_matrix, k: int, drop_diag: bool = True) -> sparse.csr_matrix:
    """逐行取 top-k，避免把 9k x 9k 相似度矩阵展开成稠密数组。"""
    mat = mat.tocsr()
    n = mat.shape[0]
    data, indices, indptr = [], [], np.zeros(n + 1, dtype=np.int64)
    for row in range(n):
        s, e = mat.indptr[row], mat.indptr[row + 1]
        cols = mat.indices[s:e]
        vals = mat.data[s:e]
        if drop_diag:
            keep = cols != row
            cols, vals = cols[keep], vals[keep]
        positive = vals > 0
        cols, vals = cols[positive], vals[positive]
        if cols.size:
            take = min(k, cols.size)
            part = np.argpartition(-vals, take - 1)[:take]
            part = part[np.argsort(-vals[part])]
            data.extend(vals[part].tolist())
            indices.extend(cols[part].tolist())
        indptr[row + 1] = len(data)
    return sparse.csr_matrix(
        (np.asarray(data, dtype=np.float64), np.asarray(indices, dtype=np.int64), indptr),
        shape=mat.shape,
    )


class ItemCF:
    """Item-based CF：在「评分 - 基线」的残差矩阵上算余弦相似，取 top-k 邻居。

    预测用带符号的加权平均（保留负相关信号），排序用「用户喜爱物品的正相似度累加」。
    """

    def __init__(self, k: int = 200, shrinkage: float = 10.0):
        self.k = k
        self.shrinkage = shrinkage
        self.baseline = BaselinePredictor()
        self.sim: sparse.csr_matrix | None = None
        self.R_res: sparse.csr_matrix | None = None
        self.R_positive: sparse.csr_matrix | None = None
        self.liked: sparse.csr_matrix | None = None

    def fit(
        self,
        u: np.ndarray,
        i: np.ndarray,
        r: np.ndarray,
        n_users: int = 0,
        n_items: int = 0,
        relevance_threshold: float = 4.0,
        **kwargs,
    ) -> "ItemCF":
        self.baseline.fit(u, i, r, n_users=n_users, n_items=n_items)
        n_users, n_items = self.baseline.bu.shape[0], self.baseline.bi.shape[0]
        resid = r - self.baseline.predict(u, i)
        R = sparse.csr_matrix(
            (resid, (u, i)), shape=(n_users, n_items), dtype=np.float64
        )
        self.R_res = R
        positive = np.clip(resid, 0.0, None)
        self.R_positive = sparse.csr_matrix(
            (positive, (u, i)), shape=(n_users, n_items), dtype=np.float64
        )
        self.R_positive.eliminate_zeros()
        strength = np.where(r >= relevance_threshold, r - relevance_threshold + 0.5, 0.0)
        self.liked = sparse.csr_matrix(
            (strength, (u, i)), shape=(n_users, n_items), dtype=np.float64
        )
        self.liked.sum_duplicates()
        self.liked.eliminate_zeros()

        cooc = (R.T @ R).tocoo()
        norms = np.sqrt(np.asarray((R.multiply(R)).sum(axis=0)).ravel())
        denom = norms[cooc.row] * norms[cooc.col] + self.shrinkage
        sim = sparse.csr_matrix(
            (cooc.data / np.maximum(denom, 1e-9), (cooc.row, cooc.col)),
            shape=(n_items, n_items),
        )
        # 截断 top-k 后相似度不再对称，取双向最大值让「预测方向」和「排序方向」一致
        top = _topk_per_row(sim, self.k)
        self.sim = top.maximum(top.T).tocsr()
        row_sum = np.asarray(abs(self.sim).sum(axis=1)).ravel()
        self.sim_norm = self.sim.multiply(1.0 / np.where(row_sum > 0, row_sum, 1.0)).tocsr()
        return self

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        """基线 + 邻居残差的加权平均。"""
        out = self.baseline.predict(u, i)
        for pos in range(len(u)):
            row = self.sim_norm.getrow(int(i[pos]))
            if row.nnz == 0:
                continue
            user_row = self.R_res.getrow(int(u[pos]))
            shared = np.intersect1d(row.indices, user_row.indices, assume_unique=False)
            if shared.size:
                num = float(row.data[np.isin(row.indices, shared)] @ user_row.data[
                    np.isin(user_row.indices, shared)
                ])
                den = float(np.abs(row.data[np.isin(row.indices, shared)]).sum())
                out[pos] += num / max(den, 1e-9)
        return out

    def rank_scores(self, user: int) -> np.ndarray:
        """score(i) = sum_{j in liked(u)} w_j * sim(j, i)，即喜爱物品的邻居投票。

        用户没有任何 >= threshold 的评分时退化为「正残差投票」，避免该路信号直接归零。
        """
        liked = self.liked.getrow(user)
        if liked.nnz == 0:
            liked = self.R_positive.getrow(user)
        if liked.nnz == 0:
            return np.zeros(self.sim.shape[1], dtype=np.float64)
        return np.asarray((liked @ self.sim).todense()).ravel()
