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

/* ---------------------------------------------------- 自定义电影 & 新用户模拟 */

const guest = { seeds: [], genrePrefs: new Set(), customGenres: new Set(), visitorId: null, options: null };

function chip(label, onClick, active) {
  const node = el("button", "chip" + (active ? " selected" : ""), label);
  node.type = "button";
  if (onClick) node.addEventListener("click", onClick);
  return node;
}

async function loadOptions() {
  const opts = await getJSON("/api/demographics/options");
  guest.options = opts;

  const gender = $("gender"), age = $("age"), edu = $("education");
  gender.innerHTML = "";
  age.innerHTML = "";
  edu.innerHTML = "";
  // 占位项必须显式给 value=""，否则 select.value 会回落到中文文案
  const blank = () => {
    const o = el("option", null, "不填");
    o.value = "";
    return o;
  };
  gender.appendChild(blank());
  age.appendChild(blank());
  edu.appendChild(blank());
  opts.genders.forEach((g) => {
    const o = el("option", null, g === "F" ? "F（女）" : "M（男）");
    o.value = g;
    gender.appendChild(o);
  });
  opts.age_buckets.forEach((b) => {
    const o = el("option", null, b.label);
    o.value = b.code;
    age.appendChild(o);
  });
  opts.educations.forEach((e) => {
    const o = el("option", null, e.label);
    o.value = e.code;
    edu.appendChild(o);
  });

  const picker = $("genrePicker"), pref = $("genrePrefPicker");
  picker.innerHTML = "";
  pref.innerHTML = "";
  picker.appendChild(el("span", "empty-hint", "给新片选类型："));
  pref.appendChild(el("span", "empty-hint", "我偏好的类型："));
  opts.genres.forEach((g) => {
    picker.appendChild(chip(g, () => {
      guest.customGenres.has(g) ? guest.customGenres.delete(g) : guest.customGenres.add(g);
      picker.querySelectorAll(".chip").forEach((c) => {
        if (c.textContent === g) c.classList.toggle("selected", guest.customGenres.has(g));
      });
    }));
    pref.appendChild(chip(g, () => {
      guest.genrePrefs.has(g) ? guest.genrePrefs.delete(g) : guest.genrePrefs.add(g);
      pref.querySelectorAll(".chip").forEach((c) => {
        if (c.textContent === g) c.classList.toggle("selected", guest.genrePrefs.has(g));
      });
    }));
  });
  return opts;
}

async function refreshCatalog() {
  const [catalog, movies] = await Promise.all([
    getJSON("/api/catalog"),
    getJSON("/api/custom-movies?limit=24"),
  ]);
  $("catalogMeta").innerHTML = "";
  $("catalogMeta").appendChild(el("span", null, `候选集 ${catalog.searchable} 部 · 内置 `));
  $("catalogMeta").appendChild(el("b", null, catalog.n_base));
  $("catalogMeta").appendChild(el("span", null, ` · 我录入的 `));
  $("catalogMeta").appendChild(el("b", null, catalog.n_custom));

  const grid = $("customGrid");
  grid.innerHTML = "";
  if (!movies.length) return grid.appendChild(el("p", "empty", "还没有自定义电影"));
  movies.forEach((m) => {
    const card = movieCard(m, 1, { strength: 0.35 });
    card.querySelector(".rank").textContent = "新";
    const del = el("button", "ghost tiny", "删除");
    del.type = "button";
    del.addEventListener("click", async () => {
      await postJSON(`/api/movies/${m.movie_id}`, null, "DELETE");
      await refreshCatalog();
    });
    card.appendChild(del);
    grid.appendChild(card);
  });
}

async function submitMovie(event) {
  event.preventDefault();
  const title = $("mvTitle").value.trim();
  const msg = $("movieMsg");
  msg.textContent = "";
  if (!title) return;
  const yearRaw = $("mvYear").value.trim();
  try {
    const res = await postJSON("/api/movies", {
      title,
      year: yearRaw ? parseInt(yearRaw, 10) : null,
      genres: [...guest.customGenres],
      tags: $("mvTags").value.trim(),
    });
    msg.textContent = `已加入片库，movie_id=${res.movie_id}（冷启动：只有内容特征可用）`;
    $("mvTitle").value = "";
    $("mvTags").value = "";
    await refreshCatalog();
  } catch (err) {
    msg.textContent = "录入失败: " + err.message;
  }
}

let seedTimer;
async function onSeedInput() {
  const q = $("seedSearch").value.trim();
  clearTimeout(seedTimer);
  if (q.length < 2) return;
  seedTimer = setTimeout(async () => {
    const items = await getJSON(`/api/search?q=${encodeURIComponent(q)}&limit=10`);
    guest.searchHits = items;
    const list = $("seedList");
    list.innerHTML = "";
    items.forEach((m) => {
      const opt = el("option");
      opt.value = m.title;
      list.appendChild(opt);
    });
  }, 250);
}

async function addSeed() {
  const title = $("seedSearch").value.trim().toLowerCase();
  const hits = guest.searchHits || [];
  const match = hits.find((m) => m.title.toLowerCase() === title) || hits[0];
  if (!match) return flashVisitor("没找到这部电影，先搜索选一个片名");
  const rating = parseFloat($("seedRating").value);
  guest.seeds = guest.seeds.filter((s) => s.movie_id !== match.movie_id);
  guest.seeds.push({ movie_id: match.movie_id, title: match.title, rating, cold_start: match.cold_start });
  renderSeeds();
  $("seedSearch").value = "";
}

function renderSeeds() {
  const box = $("seedChips");
  box.innerHTML = "";
  if (!guest.seeds.length) {
    box.appendChild(el("span", "empty-hint", "片单为空时只会用到属性与类型偏好"));
    return;
  }
  guest.seeds.forEach((s) => {
    box.appendChild(
      chip(`${s.title} · ${s.rating}`, () => {
        guest.seeds = guest.seeds.filter((x) => x !== s);
        renderSeeds();
      }, true)
    );
  });
}

function flashVisitor(text) {
  $("visitorMeta").textContent = text;
}

async function generateGuest() {
  flashVisitor("计算中…");
  $("guestGrid").innerHTML = "";
  $("guestGrid").appendChild(el("p", "empty", "正在折算用户向量…"));
  try {
    const visitor = await postJSON("/api/visitors", {
      name: "web-session",
      gender: $("gender").value || null,
      age_bucket: $("age").value || null,
      education: $("education").value || null,
      favorite_genres: [...guest.genrePrefs],
      ratings: guest.seeds.map((s) => ({ movie_id: s.movie_id, rating: s.rating })),
    });
    guest.visitorId = visitor.visitor_id;
    const slots = parseInt($("slots").value, 10);
    const params = new URLSearchParams({
      k: 12,
      use_demographics: String($("useDemo").checked),
      cold_start_slots: String(slots),
    });
    const recs = await getJSON(`/api/visitors/${visitor.visitor_id}/recommendations?${params}`);
    const grid = $("guestGrid");
    grid.innerHTML = "";
    const strengths = strengthList(recs.map((r) => r.score));
    recs.forEach((r, i) => grid.appendChild(movieCard(r, r.rank, { strength: strengths[i], reasons: r.reasons })));

    const meta = $("visitorMeta");
    meta.innerHTML = "";
    const group = visitor.demographic_group || {};
    meta.appendChild(el("span", null, `visitor #${visitor.visitor_id} · fold-in 用了 `));
    meta.appendChild(el("b", null, visitor.fold_in_support));
    meta.appendChild(el("span", null, ` 条评分 · 人群组 `));
    meta.appendChild(el("b", null, group.group_key || "未使用"));
    if (group.group_support) {
      meta.appendChild(el("span", null, `（n=${group.group_support}，粒度 ${group.granularity}）`));
    }
    if (group.top_positive && group.top_positive.length) {
      meta.appendChild(el("span", null, " 偏爱 "));
      group.top_positive.forEach((p) => meta.appendChild(el("span", "chip", `${p.genre} +${p.lift}`)));
    }
    if (!visitor.prior_available) {
      meta.appendChild(el("span", "empty-hint", " · 未加载 ml-1m 先验，人群属性不参与打分"));
    }
  } catch (err) {
    flashVisitor("生成失败: " + err.message);
    renderEmpty($("guestGrid"), err.message, true);
  }
}

async function postJSON(url, body, method) {
  const res = await fetch(url, {
    method: method || (body === null ? "DELETE" : "POST"),
    headers: body === null ? {} : { "Content-Type": "application/json" },
    body: body === null ? null : JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const payload = await res.json();
      detail = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
    } catch (_) { /* 无 JSON 错误体 */ }
    throw new Error(detail);
  }
  return res.json();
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

  $("movieForm").addEventListener("submit", submitMovie);
  $("addSeed").addEventListener("click", addSeed);
  $("genRec").addEventListener("click", generateGuest);
  $("seedSearch").addEventListener("input", onSeedInput);
  $("slots").addEventListener("input", () => { $("slotsVal").textContent = $("slots").value; });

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
  try {
    await loadOptions();
    await refreshCatalog();
  } catch (err) {
    $("catalogMeta").textContent = "自定义目录不可用: " + err.message;
  }
}

boot();
