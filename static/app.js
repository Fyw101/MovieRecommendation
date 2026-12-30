const state = { user: 1, k: 10, strategy: "hybrid", simMode: "content", movie: null };

const $ = (id) => document.getElementById(id);

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) { /* 非 JSON 错误体 */ }
    throw new Error(detail);
  }
  return res.json();
}

const fmtCount = (n) => (n >= 1000 ? (n / 1000).toFixed(1) + "k" : String(n));

/**
 * strength: 0~1，由调用方按当前列表归一化（融合分本身没有绝对物理含义）。
 */
function movieCard(item, index, opts = {}) {
  const card = el("article", "card");

  const head = el("div", "card-head");
  head.appendChild(el("span", "rank", "#" + index));
  const titleBox = el("div");
  titleBox.appendChild(el("h3", null, item.title));
  titleBox.appendChild(el("div", "year", item.year ? `${item.year}` : "年份未知"));
  head.appendChild(titleBox);
  card.appendChild(head);

  const chips = el("div", "chips");
  (item.genres || []).slice(0, 4).forEach((g) => chips.appendChild(el("span", "chip", g)));
  card.appendChild(chips);

  const bar = el("div", "bar");
  const fill = el("i");
  fill.style.width = Math.max(4, Math.round((opts.strength ?? 0.5) * 100)) + "%";
  bar.appendChild(fill);
  card.appendChild(bar);

  const foot = el("div", "card-foot");
  if (item.similarity !== undefined) {
    foot.appendChild(el("span", "star", `相似度 ${item.similarity.toFixed(2)}`));
  } else if (item.mean_rating) {
    foot.appendChild(
      el("span", "star", `★ ${item.mean_rating} · ${fmtCount(item.rating_count || 0)} 人评分`)
    );
  } else {
    foot.appendChild(el("span", "star", "暂无评分记录"));
  }
  if (item.imdb_id) {
    const link = el("a", "imdb", "IMDb");
    link.href = `https://www.imdb.com/title/${item.imdb_id}/`;
    link.target = "_blank";
    link.rel = "noopener";
    foot.appendChild(link);
  }
  card.appendChild(foot);

  if (opts.reasons && opts.reasons.length) {
    const list = el("ul", "reasons");
    opts.reasons.forEach((r) => list.appendChild(el("li", null, r)));
    card.appendChild(list);
  }
  return card;
}

function strengthList(values) {
  if (!values.length) return [];
  const max = Math.max(...values);
  const min = Math.min(...values);
  const span = max - min;
  // 只有 1 条或分数全相等时给满格，避免除零
  return values.map((v) => (span > 1e-9 ? 0.12 + 0.88 * ((v - min) / span) : 1));
}

function renderEmpty(grid, message, isError) {
  grid.innerHTML = "";
  grid.appendChild(el("p", isError ? "empty error" : "empty", message));
}

async function loadRecommendations() {
  const grid = $("recGrid");
  renderEmpty(grid, "加载中…");
  try {
    const [recs, profile] = await Promise.all([
      getJSON(`/api/users/${state.user}/recommendations?k=${state.k}&strategy=${state.strategy}`),
      getJSON(`/api/users/${state.user}/profile`).catch(() => null),
    ]);
    grid.innerHTML = "";
    if (!recs.length) return renderEmpty(grid, "该用户没有可推荐的候选（可能已看完全部目录）");
    const strengths = strengthList(recs.map((r) => r.score));
    recs.forEach((r, i) =>
      grid.appendChild(
        movieCard(r, r.rank, {
          strength: strengths[i],
          reasons: r.reasons,
          predicted: r.predicted_rating,
        })
      )
    );
    if (profile) {
      const meta = $("userMeta");
      meta.innerHTML = "";
      meta.appendChild(el("span", null, `用户 ${profile.user_id} · 训练集内看过 `));
      meta.appendChild(el("b", null, profile.rated_count));
      meta.appendChild(el("span", null, ` 部 · 平均分 ${profile.mean_rating ?? "-"} · 偏好类型 `));
      (profile.favorite_genres || []).forEach((g) => meta.appendChild(el("span", "chip", g)));
      if (recs[0].predicted_rating !== null) {
        meta.appendChild(
          el("span", null, ` · 首位候选 MF 预估 ${recs[0].predicted_rating} 星`)
        );
      }
    }
  } catch (err) {
    renderEmpty(grid, err.message, true);
    $("userMeta").textContent = "";
  }
}

async function loadSimilar(movie) {
  const grid = $("simGrid");
  $("simMeta").innerHTML = "";
  try {
    const items = await getJSON(`/api/movies/${movie.movie_id}/similar?k=12&strategy=${state.simMode}`);
    grid.innerHTML = "";
    if (!items.length) return renderEmpty(grid, "没有找到相似电影（该片的共现/特征过于稀疏）");
    const strengths = strengthList(items.map((m) => m.similarity));
    $("simMeta").appendChild(el("span", null, `与《${movie.title}》最接近的 ${items.length} 部 · `));
    $("simMeta").appendChild(
      el("span", null, state.simMode === "content" ? "类型 + 用户标签特征" : "共同评分共现（ItemCF）")
    );
    items.forEach((m, i) => grid.appendChild(movieCard(m, i + 1, { strength: strengths[i] })));
  } catch (err) {
    renderEmpty($("simGrid"), err.message, true);
  }
}

let searchTimer;
async function onSearchInput() {
  const q = $("movieSearch").value.trim();
  clearTimeout(searchTimer);
  if (q.length < 2) return;
  searchTimer = setTimeout(async () => {
    try {
      const items = await getJSON(`/api/search?q=${encodeURIComponent(q)}&limit=10`);
      const list = $("movieList");
      list.innerHTML = "";
      items.forEach((m) => {
        const opt = el("option");
        opt.value = m.title;
        list.appendChild(opt);
      });
      const exact = items.find((m) => m.title.toLowerCase() === q.toLowerCase()) || items[0];
      if (exact) {
        state.movie = exact;
        await loadSimilar(exact);
      }
    } catch (err) {
      renderEmpty($("simGrid"), err.message, true);
    }
  }, 250);
}

function bindPills(containerId, dataKey, onPick) {
  $(containerId).addEventListener("click", (ev) => {
    const btn = ev.target.closest(".pill");
    if (!btn) return;
    [...$(containerId).querySelectorAll(".pill")].forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    onPick(btn.dataset[dataKey]);
  });
}

async function boot() {
  bindPills("strategyPills", "strategy", (s) => { state.strategy = s; loadRecommendations(); });
  bindPills("simPills", "mode", (m) => { state.simMode = m; if (state.movie) loadSimilar(state.movie); });

  $("userId").addEventListener("change", () => {
    state.user = parseInt($("userId").value, 10) || 1;
    loadRecommendations();
  });
  $("randomUser").addEventListener("click", () => {
    const total = parseInt($("userId").max, 10) || 610;
    state.user = 1 + Math.floor(Math.random() * total);
    $("userId").value = state.user;
    loadRecommendations();
  });
  $("topK").addEventListener("input", () => {
    state.k = parseInt($("topK").value, 10);
    $("kValue").textContent = state.k;
  });
  $("topK").addEventListener("change", loadRecommendations);
  $("movieSearch").addEventListener("input", onSearchInput);

  try {
    const health = await getJSON("/health");
    const status = $("status");
    status.textContent = health.model_loaded
      ? `模型就绪 · ${health.dataset.ratings} 条评分 / ${health.dataset.catalog_size} 部电影`
      : "模型未加载，请先运行 python -m movierec.train";
    status.classList.add(health.model_loaded ? "ok" : "err");
    if (health.dataset) $("userId").max = health.dataset.users;
  } catch (err) {
    $("status").textContent = "后端不可用: " + err.message;
    $("status").classList.add("err");
  }
  await loadRecommendations();
}

boot();
