"use strict";

const $ = (selector) => document.querySelector(selector);
const state = {
  papers: [],
  domains: [],
  selected: new Set(),
  scopeLimit: 60,
  libraryPage: 1,
  libraryPageSize: 24,
  graph: null,
  graphMode: "paths",
  evidence: new Map(),
  assets: new Map(),
  vlmAvailable: false,
  files: [],
  busy: false,
};
const kindNames = {research_paper: "研究论文", research_plan: "研究计划", review: "综述"};
const statusNames = {framework: "框架定义", illustrative: "图示示例", proposal: "研究计划", reported: "文献报道", partial: "部分路径", mention: "术语出现"};
const roleDisplay = {Material: "Material 材料", Architecture: "Architecture 架构", Structure: "Architecture 架构", Sensor: "Architecture 架构", Response: "Response 响应", Signal: "Response 响应", System: "System 系统", Application: "System 系统"};
const colors = {Material: "#6786dc", Architecture: "#69aa99", Sensor: "#69aa99", Structure: "#69aa99", Response: "#c0a16a", Signal: "#c0a16a", System: "#9b85c9", Application: "#9b85c9", Paper: "#3f64ed"};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const value = await response.json().catch(() => ({}));
    throw new Error(typeof value.detail === "string" ? value.detail : `请求未完成（HTTP ${response.status}）`);
  }
  return response.json();
}

function paperName(id) {
  const paper = state.papers.find(item => item.id === id);
  return paper?.metadata?.short_name || paper?.title || id;
}

function domainLabel(paper) {
  return paper?.metadata?.domain_name_zh || paper?.metadata?.domain_id || "通用材料";
}

function filteredScopePapers() {
  const dom = $("#scope-domain").value;
  const q = ($("#scope-search").value || "").trim().toLowerCase();
  return state.papers.filter(p => {
    if (dom && (p.metadata?.domain_id || "general") !== dom) return false;
    if (q) {
      const hay = `${p.title} ${p.id} ${p.metadata?.doi || ""} ${p.metadata?.domain_name_zh || ""} ${p.source_name || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function queryScope() {
  const dom = $("#scope-domain").value || null;
  if (!state.papers.length) return {paper_ids: null, domain_id: null};
  if (state.selected.size === state.papers.length && !dom) return {paper_ids: null, domain_id: null};
  const visible = filteredScopePapers();
  const visibleIds = new Set(visible.map(p => p.id));
  const selectedInVisible = [...state.selected].filter(id => visibleIds.has(id));
  if (dom && selectedInVisible.length === visible.length) {
    return {paper_ids: null, domain_id: dom};
  }
  const active = dom ? selectedInVisible : [...state.selected];
  if (!active.length) throw new Error("请至少选择一篇论文或一个领域作为检索范围。");
  return {paper_ids: active.length === state.papers.length ? null : active, domain_id: null};
}

function setTab(tab) {
  document.querySelectorAll(".view").forEach(node => node.classList.toggle("active", node.id === `view-${tab}`));
  document.querySelectorAll(".nav-button").forEach(node => node.classList.toggle("active", node.dataset.tab === tab));
  $("#breadcrumb").textContent = `工作台 / ${{chat: "多模态问答", graph: "MARS 图谱", library: "论文与图库"}[tab]}`;
  if (tab === "graph") loadGraph().catch(showError);
}

function showError(error) {
  const node = $("#query-error");
  node.textContent = error.message || "操作未完成，请重试。";
  node.classList.remove("hidden");
}

function populateDomainSelect(selectEl, preserveValue = true) {
  const prev = preserveValue ? selectEl.value : "";
  selectEl.replaceChildren();
  const allOpt = el("option", "", `全部领域 (${state.papers.length})`);
  allOpt.value = "";
  selectEl.append(allOpt);
  for (const d of state.domains) {
    const opt = el("option", "", `${d.name} (${d.count})`);
    opt.value = d.domain_id;
    selectEl.append(opt);
  }
  if (state.domains.some(d => d.domain_id === prev)) selectEl.value = prev;
}

async function refresh() {
  const [stats, library] = await Promise.all([api("/api/stats"), api("/api/papers")]);
  const previous = new Set(state.papers.map(paper => paper.id));
  state.papers = library.items;
  state.domains = stats.domains || [];
  state.vlmAvailable = Boolean(stats.vlm_available);
  state.papers.forEach(paper => {if (!previous.has(paper.id)) state.selected.add(paper.id);});
  state.selected = new Set([...state.selected].filter(id => state.papers.some(paper => paper.id === id)));

  const statsNode = $("#stats");
  statsNode.replaceChildren();
  for (const [name, value] of [
    ["论文", stats.papers],
    ["证据切片", stats.evidence],
    ["图表资产", stats.assets ?? 0],
    ["MARS 路径", stats.trajectories],
  ]) {
    const card = el("div", "stat");
    card.append(el("span", "", name), el("strong", "", String(value)));
    statsNode.append(card);
  }
  $("#connection").textContent = `已连接 · ${stats.papers} 篇`;
  $("#vlm-badge").textContent = stats.vlm_available ? `VLM: ${stats.vlm_model || "Qwen"}` : "VLM 未配置（仍可展示原图）";
  $("#embedding-label").textContent = `${stats.storage_backend === "mysql" ? "MySQL" : "SQLite"} · ${stats.embedding_backend === "tfidf" ? "TF-IDF 向量" : "BGE-M3 向量"} · MARS Schema`;

  $("#use-llm").checked = stats.generation_available;
  $("#use-llm").disabled = !stats.generation_available;
  $("#use-llm").parentElement.title = stats.generation_available ? "使用已配置的生成模型综合已打开证据" : "未配置生成模型，仍可检索并查看原文与原图";

  $("#use-vlm").checked = stats.vlm_available;
  $("#use-vlm").disabled = !stats.vlm_available;
  $("#use-vlm").parentElement.title = stats.vlm_available ? "调用服务器 Qwen 多模态模型生成观测账本与条件门控" : "请在 .env.science 配置 SCIENCE_VLM_BASE_URL 启用服务器 Qwen 多模态读图";

  populateDomainSelect($("#scope-domain"));
  populateDomainSelect($("#graph-domain"));
  populateDomainSelect($("#library-domain"));
  syncGraphPaperSelect();
  renderScope();
  renderLibrary();
}

function syncGraphPaperSelect() {
  const dom = $("#graph-domain").value;
  const graphSelect = $("#graph-paper");
  const prev = graphSelect.value;
  graphSelect.replaceChildren();
  const allOption = el("option", "", dom ? "该领域前 60 条路径" : "当前范围前 60 条路径");
  allOption.value = "";
  graphSelect.append(allOption);
  const candidates = state.papers.filter(p => !dom || (p.metadata?.domain_id || "general") === dom);
  for (const paper of candidates.slice(0, 300)) {
    const option = el("option", "", paper.metadata?.short_name || paper.title);
    option.value = paper.id;
    graphSelect.append(option);
  }
  if (candidates.some(p => p.id === prev)) graphSelect.value = prev;
}

function renderScope() {
  const root = $("#paper-scope");
  root.replaceChildren();
  const list = filteredScopePapers();
  const selectedCount = list.filter(p => state.selected.has(p.id)).length;
  $("#scope-summary").textContent = `已选 ${selectedCount} / ${list.length} 篇`;
  if (!state.papers.length) {
    root.append(el("p", "muted", "论文库为空，请先导入 PDF 或 MARS-MM 数据。"));
    return;
  }
  if (!list.length) {
    root.append(el("p", "muted", "当前筛选条件下没有论文。"));
    return;
  }
  const shown = list.slice(0, state.scopeLimit);
  for (const paper of shown) {
    const label = el("label", "scope-paper");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = state.selected.has(paper.id);
    checkbox.addEventListener("change", () => {
      checkbox.checked ? state.selected.add(paper.id) : state.selected.delete(paper.id);
      $("#scope-summary").textContent = `已选 ${list.filter(p => state.selected.has(p.id)).length} / ${list.length} 篇`;
    });
    const copy = el("div");
    const figHint = paper.asset_count ? ` · ${paper.asset_count} 图` : "";
    copy.append(
      el("strong", "", paper.metadata?.short_name || paper.title),
      el("small", "", `${domainLabel(paper)}${figHint}`),
    );
    label.append(checkbox, copy);
    root.append(label);
  }
  if (list.length > state.scopeLimit) {
    const more = el("button", "secondary-button scope-more", `展开更多（还有 ${list.length - state.scopeLimit} 篇）`);
    more.type = "button";
    more.addEventListener("click", () => {state.scopeLimit += 80; renderScope();});
    root.append(more);
  }
}

function filteredLibraryPapers() {
  const dom = $("#library-domain").value;
  const q = ($("#library-search").value || "").trim().toLowerCase();
  return state.papers.filter(p => {
    if (dom && (p.metadata?.domain_id || "general") !== dom) return false;
    if (q) {
      const hay = `${p.title} ${p.id} ${p.metadata?.doi || ""} ${p.metadata?.journal || ""} ${p.metadata?.domain_name_zh || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function renderLibrary() {
  const root = $("#library-list");
  root.replaceChildren();
  const filtered = filteredLibraryPapers();
  const totalPages = Math.max(1, Math.ceil(filtered.length / state.libraryPageSize));
  state.libraryPage = Math.min(state.libraryPage, totalPages);
  const start = (state.libraryPage - 1) * state.libraryPageSize;
  const pageItems = filtered.slice(start, start + state.libraryPageSize);

  $("#library-summary").textContent = `共 ${filtered.length} 篇`;
  $("#page-info").textContent = `${state.libraryPage} / ${totalPages}`;
  $("#page-prev").disabled = state.libraryPage <= 1;
  $("#page-next").disabled = state.libraryPage >= totalPages;

  for (const paper of pageItems) {
    const card = el("article", "paper-card");
    const badges = el("div", "paper-badges");
    badges.append(el("span", "paper-domain", domainLabel(paper)));
    if (paper.asset_count) badges.append(el("span", "paper-kind", `${paper.asset_count} 张原图`));
    if (paper.trajectory_count) badges.append(el("span", "paper-kind", `${paper.trajectory_count} 条 MARS`));
    card.append(badges, el("h2", "", paper.title));
    if (paper.metadata?.doi) {
      const citation = el("p");
      const doiLink = el("a", "", `DOI: ${paper.metadata.doi}`);
      doiLink.href = `https://doi.org/${encodeURIComponent(paper.metadata.doi).replaceAll("%2F", "/")}`;
      doiLink.target = "_blank"; doiLink.rel = "noopener";
      citation.append(doiLink);
      card.append(citation);
    }
    card.append(el("p", "", paper.metadata?.note || paper.source_name));
    const footer = el("div", "paper-footer");
    footer.append(el("span", "", `${paper.evidence_count} 条证据`));
    const actions = el("div", "paper-actions");
    if (paper.asset_count) {
      const figBtn = el("button", "text-button", "查看原图");
      figBtn.type = "button";
      figBtn.addEventListener("click", () => showPaperGallery(paper));
      actions.append(figBtn);
    }
    const link = el("a", "", "打开 PDF ↗");
    link.href = `/api/papers/${encodeURIComponent(paper.id)}/file`;
    link.target = "_blank"; link.rel = "noopener";
    actions.append(link);
    footer.append(actions);
    card.append(footer);
    root.append(card);
  }
  if (!pageItems.length) root.append(el("p", "muted", "当前条件下没有文献。"));
}

async function showPaperGallery(paper) {
  try {
    const data = await api(`/api/papers/${encodeURIComponent(paper.id)}/assets`);
    const content = $("#dialog-content");
    content.replaceChildren();
    content.append(
      el("h2", "dialog-title", paper.title),
      el("div", "dialog-meta", `${domainLabel(paper)} · 共 ${data.items.length} 项图表资产`),
    );
    const grid = el("div", "gallery-grid");
    for (const asset of data.items) {
      state.assets.set(asset.id, asset);
      const card = el("div", "gallery-card");
      if (asset.kind === "table") {
        const badge = el("div", "table-card-preview", `📊 XML 原文表格 · ${(asset.metadata?.rows || []).length} 行 × ${(asset.metadata?.headers || []).length} 列`);
        card.append(badge, el("strong", "", `${asset.label} · 原表`), el("p", "", (asset.caption || "").slice(0, 120)));
      } else {
        const img = document.createElement("img");
        img.src = asset.image_url;
        img.alt = asset.label;
        img.loading = "lazy";
        card.append(img, el("strong", "", `${asset.label}${asset.contains_microscopy ? " · 显微图" : ""}`), el("p", "", (asset.caption || "").slice(0, 120)));
      }
      card.addEventListener("click", () => showAssetLightbox(asset));
      grid.append(card);
    }
    content.append(grid);
    if (!$("#evidence-dialog").open) $("#evidence-dialog").showModal();
  } catch (error) {showError(error);}
}

function showAssetLightbox(asset) {
  state.assets.set(asset.id, asset);
  const content = $("#dialog-content");
  content.replaceChildren();
  content.append(
    el("h2", "dialog-title", `${asset.label} · ${asset.paper_title || paperName(asset.paper_id)}`),
    el("div", "dialog-meta", `${asset.id} · ${asset.kind === "table" ? "XML 结构化原表" : `第 ${asset.page || 1} 页 · ${asset.image_function || "科学图像"}${asset.contains_microscopy ? " · 含显微表征" : ""}`}`),
  );
  if (asset.kind === "table") {
    if (asset.caption) content.append(el("div", "source-text lightbox-caption", asset.caption));
    const headers = asset.metadata?.headers || [];
    const rows = asset.metadata?.rows || [];
    if (headers.length && rows.length) {
      const wrap = el("div", "table-scroll");
      const tbl = document.createElement("table");
      tbl.className = "compare-table";
      const thead = document.createElement("thead");
      const hr = document.createElement("tr");
      for (const h of headers) hr.append(el("th", "", h || "—"));
      thead.append(hr);
      tbl.append(thead);
      const tbody = document.createElement("tbody");
      for (const row of rows) {
        const tr = document.createElement("tr");
        for (const c of row) tr.append(el("td", "", c || "—"));
        tbody.append(tr);
      }
      tbl.append(tbody);
      wrap.append(tbl);
      content.append(wrap);
    }
  } else {
    const wrap = el("div", "lightbox-image-wrap");
    const img = document.createElement("img");
    img.src = asset.image_url;
    img.alt = asset.label;
    wrap.append(img);
    content.append(wrap);
    if (asset.caption) content.append(el("div", "source-text lightbox-caption", asset.caption));

    const vlmBox = el("div", "vlm-box");
    const vlmHeader = el("div", "vlm-box-head");
    vlmHeader.append(el("strong", "", "服务器 Qwen 多模态视觉解析"));
    const analyzeBtn = el("button", "primary-button", asset.vlm_summary ? "重新用 Qwen 精读" : "用服务器 Qwen 深度读图");
    analyzeBtn.type = "button";
    analyzeBtn.disabled = !state.vlmAvailable;
    vlmHeader.append(analyzeBtn);
    vlmBox.append(vlmHeader);
    const vlmBody = el("div", "vlm-summary", asset.vlm_summary || (state.vlmAvailable ? "点击右侧按钮调用服务器 Qwen 多模态模型提取图内样本、数值与实验条件。" : "当前未配置服务器 VLM 地址（SCIENCE_VLM_BASE_URL）。"));
    vlmBox.append(vlmBody);
    analyzeBtn.addEventListener("click", async () => {
      analyzeBtn.disabled = true;
      analyzeBtn.textContent = "Qwen 读图中…";
      vlmBody.textContent = "正在将原图发送至服务器 Qwen 多模态模型解析…";
      try {
        const resp = await api(`/api/papers/${encodeURIComponent(asset.paper_id)}/assets/${encodeURIComponent(asset.id)}/analyze`, {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({force: Boolean(asset.vlm_summary)}),
        });
        asset.vlm_summary = resp.summary;
        vlmBody.textContent = resp.summary;
        analyzeBtn.textContent = "重新用 Qwen 精读";
      } catch (error) {
        vlmBody.textContent = "读图失败：" + error.message;
        analyzeBtn.textContent = "重试 Qwen 读图";
      } finally {
        analyzeBtn.disabled = false;
      }
    });
    content.append(vlmBox);
  }

  const link = el("a", "source-link", `打开原始 PDF，第 ${asset.page || 1} 页 ↗`);
  link.href = `/api/papers/${encodeURIComponent(asset.paper_id)}/file#page=${asset.page || 1}`;
  link.target = "_blank"; link.rel = "noopener";
  content.append(link);
  if (!$("#evidence-dialog").open) $("#evidence-dialog").showModal();
}

async function showEvidence(id) {
  try {
    const record = await api(`/api/evidence/${encodeURIComponent(id)}`);
    state.evidence.set(id, record);
    const content = $("#dialog-content");
    content.replaceChildren();
    content.append(
      el("h2", "dialog-title", record.paper_title),
      el("div", "dialog-meta", `${id} · 第 ${record.page} 页 · ${record.section} · ${kindNames[record.paper_kind] || record.paper_kind}`),
      el("div", "source-text", record.content),
    );
    if (record.assets?.length) {
      content.append(el("h3", "dialog-sub", `关联原论文图片 (${record.assets.length})`));
      const strip = el("div", "asset-strip");
      for (const asset of record.assets) {
        state.assets.set(asset.id, asset);
        strip.append(buildAssetThumb(asset));
      }
      content.append(strip);
    }
    const link = el("a", "source-link", `打开原始 PDF，第 ${record.page} 页 ↗`);
    link.href = `/api/papers/${encodeURIComponent(record.paper_id)}/file#page=${record.page}`;
    link.target = "_blank"; link.rel = "noopener";
    content.append(link);
    if (!$("#evidence-dialog").open) $("#evidence-dialog").showModal();
  } catch (error) {showError(error);}
}

function buildAssetThumb(asset) {
  const card = el("button", "asset-thumb");
  card.type = "button";
  if (asset.kind === "table") {
    const icon = el("div", "table-thumb-badge", "TABLE");
    const info = el("div", "asset-thumb-info");
    info.append(
      el("strong", "", `${asset.label} · XML 原表`),
      el("span", "", (asset.caption || `${(asset.metadata?.rows || []).length} 行数据`).slice(0, 72)),
    );
    card.append(icon, info);
  } else {
    const img = document.createElement("img");
    img.src = asset.image_url;
    img.alt = asset.label;
    img.loading = "lazy";
    const info = el("div", "asset-thumb-info");
    info.append(
      el("strong", "", `${asset.label}${asset.contains_microscopy ? " · 显微" : ""}`),
      el("span", "", (asset.caption || asset.image_function || "").slice(0, 72)),
    );
    card.append(img, info);
  }
  card.addEventListener("click", () => showAssetLightbox(asset));
  return card;
}

function renderComparisonTable(table) {
  const box = el("div", "table-box");
  const head = el("div", "table-head");
  head.append(el("h3", "", table.title || "结构化对比表"));
  const badgeMap = {
    compatible: ["条件门控通过 G(i,j)=1", "gate-ok"],
    "condition-mismatch": ["条件不一致 · 仅并列参考", "gate-warn"],
    "insufficient-evidence": ["条件信息不全 · 禁止直接断言优劣", "gate-warn"],
  };
  const [label, cls] = badgeMap[table.condition_status] || badgeMap["insufficient-evidence"];
  head.append(el("span", `gate-badge ${cls}`, label));
  box.append(head);

  const wrap = el("div", "table-scroll");
  const tbl = document.createElement("table");
  tbl.className = "compare-table";
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  for (const col of table.columns) hr.append(el("th", "", col));
  thead.append(hr);
  tbl.append(thead);

  const tbody = document.createElement("tbody");
  for (const row of table.rows) {
    const tr = document.createElement("tr");
    for (const cell of row) {
      const td = document.createElement("td");
      if (cell.verified && cell.evidence_id) {
        const btn = el("button", "cell-cite", cell.value || "—");
        btn.type = "button";
        btn.title = `点击查看原文来源 ${cell.evidence_id}`;
        btn.addEventListener("click", () => showEvidence(cell.evidence_id));
        td.append(btn);
      } else {
        td.textContent = cell.value || "—";
        if (cell.value) td.classList.add("cell-unverified");
      }
      tr.append(td);
    }
    tbody.append(tr);
  }
  tbl.append(tbody);
  wrap.append(tbl);
  box.append(wrap);
  return box;
}

function renderLedger(ledger) {
  const obs = ledger?.observations || [];
  const checks = ledger?.condition_checks || [];
  if (!obs.length && !checks.length) return null;
  const details = el("details", "ledger-details");
  details.open = checks.some(c => !c.compatible);
  details.append(el("summary", "", `MARS-MM 视觉观测账本（${obs.length} 条观测 · ${checks.length} 条条件门控检查）`));
  if (checks.length) {
    for (const c of checks) {
      const row = el("div", `gate-row ${c.compatible ? "gate-ok" : "gate-warn"}`);
      row.append(el("strong", "", `${c.left_sample} vs. ${c.right_sample} · ${c.status}`), el("p", "", c.reason));
      details.append(row);
    }
  }
  for (const item of obs) {
    const row = el("div", "ledger-item");
    const condStr = Object.entries(item.conditions || {}).map(([k, v]) => `${k}=${v}`).join(", ");
    row.append(
      el("div", "ledger-head", `[${item.mars_role}] ${item.sample || "未命名样本"} · ${item.panel_or_trace || item.asset_id}`),
      el("p", "", item.observation),
      el("small", "muted", `${item.quantity ? `${item.quantity}: ${item.value} ${item.unit}` : ""}${condStr ? ` · 条件: ${condStr}` : ""}`),
    );
    details.append(row);
  }
  return details;
}

function renderResult(result) {
  const root = $("#answer");
  root.replaceChildren();
  root.classList.remove("hidden");
  state.assets.clear();
  for (const a of result.assets || []) state.assets.set(a.id, a);

  const top = el("div", "answer-top");
  top.append(el("h2", "", "回答与多模态证据"));
  const statusText = {supported: "来源已绑定", partial: "部分支持", insufficient: "证据不足", evidence_only: "原文检索模式"};
  top.append(el("span", `answer-badge ${result.status === "supported" ? "" : "partial"}`, statusText[result.status] || result.status));
  root.append(top);

  if (!result.claims.length) {
    root.append(el("p", "claim", "当前证据不足，无法给出有来源的回答。可以切换领域范围或调整关键词重试。"));
  }
  for (const claim of result.claims) {
    const block = el("div", "claim-block");
    const paragraph = el("p", "claim", claim.text + " ");
    for (const id of new Set(claim.citations.map(citation => citation.evidence_id))) {
      const chip = el("button", "citation-chip", id);
      chip.type = "button";
      chip.addEventListener("click", () => showEvidence(id));
      paragraph.append(chip);
    }
    block.append(paragraph);
    const linked = (claim.asset_ids || []).map(aid => state.assets.get(aid)).filter(Boolean);
    if (linked.length) {
      const strip = el("div", "asset-strip");
      for (const asset of linked) strip.append(buildAssetThumb(asset));
      block.append(strip);
    }
    root.append(block);
  }

  if (result.comparison_table) root.append(renderComparisonTable(result.comparison_table));

  const ledgerNode = renderLedger(result.observation_ledger);
  if (ledgerNode) root.append(ledgerNode);

  const boundary = el("div", "boundary-box");
  boundary.append(el("h3", "", "证据边界与条件提示"));
  for (const item of result.boundary) boundary.append(el("p", "", item));
  root.append(boundary);

  const meta = el("div", "answer-meta");
  const vlmTag = result.observation_ledger?.enabled ? `Qwen 精读 ${result.observation_ledger.inspected_asset_ids?.length || 0} 图` : `${(result.assets || []).length} 张关联原图`;
  for (const item of [
    `${result.tool_calls} / ${result.tool_budget} 次工具调用`,
    `${(result.elapsed_ms / 1000).toFixed(2)} 秒`,
    `${result.evidence.length} 条已打开原文`,
    vlmTag,
    result.generation_mode === "llm" ? "模型综合" : "原文摘录",
  ]) meta.append(el("span", "", item));
  root.append(meta);

  const details = el("details", "trace-details");
  details.append(el("summary", "", "查看检索与来源审计"));
  const logs = el("ol");
  for (const call of result.tool_trace) {
    const extra = call.assets_opened ? ` · 打开 ${call.assets_opened} 图` : "";
    logs.append(el("li", "", `${call.tool} · ${call.result_count || 0} 条记录${extra} · ${call.elapsed_ms.toFixed(0)} ms`));
  }
  details.append(logs, el("p", "", "已检查引用编号、原图编号均在本次工作区打开且摘录对齐原文。视觉读数与对比仍需以原图为准。"));
  root.append(details);

  renderEvidence(result.evidence);
  renderAssetPanel(result.assets || []);
}

function renderEvidence(records) {
  const root = $("#evidence-list");
  root.replaceChildren();
  $("#evidence-count").textContent = records.length;
  for (const record of records) {
    state.evidence.set(record.id, record);
    const card = el("article", "evidence-card");
    card.tabIndex = 0; card.setAttribute("role", "button"); card.setAttribute("aria-label", `查看证据 ${record.id}`);
    const figTag = record.asset_ids?.length ? ` · ${record.asset_ids.length} 图` : "";
    card.append(
      el("div", "evidence-id", record.id + figTag),
      el("h3", "", paperName(record.paper_id)),
      el("p", "", record.content.slice(0, 190) + (record.content.length > 190 ? "…" : "")),
    );
    const meta = el("div", "source-meta");
    meta.append(el("span", "", `第 ${record.page} 页 · ${record.section}`), el("span", "", "查看原文 ↗"));
    card.append(meta);
    card.addEventListener("click", () => showEvidence(record.id));
    card.addEventListener("keydown", event => {if (event.key === "Enter") showEvidence(record.id);});
    root.append(card);
  }
  if (!records.length) root.append(el("div", "evidence-empty", "本次没有找到可打开的相关证据。"));
}

function renderAssetPanel(assets) {
  const root = $("#asset-list");
  root.replaceChildren();
  $("#asset-count").textContent = assets.length;
  for (const asset of assets) {
    const card = el("article", "evidence-card asset-panel-card");
    const img = document.createElement("img");
    img.src = asset.image_url;
    img.alt = asset.label;
    img.loading = "lazy";
    card.append(
      img,
      el("div", "evidence-id", `${asset.label}${asset.contains_microscopy ? " · 显微表征" : ""}`),
      el("h3", "", paperName(asset.paper_id)),
      el("p", "", (asset.caption || "").slice(0, 120) + ((asset.caption || "").length > 120 ? "…" : "")),
    );
    card.addEventListener("click", () => showAssetLightbox(asset));
    root.append(card);
  }
  if (!assets.length) root.append(el("div", "evidence-empty", "本次问答没有关联到论文图片。"));
}

async function ask(event) {
  event.preventDefault();
  if (state.busy) return;
  $("#query-error").classList.add("hidden");
  try {
    const {paper_ids, domain_id} = queryScope();
    if (!state.papers.length) throw new Error("请先导入 PDF 或 MARS-MM 论文数据。");
    const question = $("#question").value.trim();
    if (!question) return;
    state.busy = true; $("#ask-button").disabled = true; $("#ask-button").textContent = "正在检索…";
    $("#chat-empty").classList.add("hidden"); $("#answer").classList.add("hidden");
    const progress = $("#progress"); progress.replaceChildren(); progress.classList.remove("hidden");
    const response = await fetch("/api/query/stream", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        query: question,
        paper_ids,
        domain_id,
        mode: $("#retrieval-mode").value,
        use_llm: $("#use-llm").checked,
        use_vlm: $("#use-vlm").checked,
      }),
    });
    if (!response.ok) throw new Error(`问答请求未完成（HTTP ${response.status}）`);
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let buffer = "", completed = false;
    function processEvent(block) {
      const lines = block.split("\n"), type = lines.find(line => line.startsWith("event:"))?.slice(6).trim();
      const raw = lines.filter(line => line.startsWith("data:")).map(line => line.slice(5).trim()).join("\n");
      if (!raw) return;
      const data = JSON.parse(raw);
      if (type === "progress") progress.append(el("span", "progress-step", "✓ " + data.label));
      if (type === "final") {renderResult(data); completed = true;}
      if (type === "error") throw new Error(data.error);
    }
    while (true) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), {stream: !done});
      let end;
      while ((end = buffer.indexOf("\n\n")) >= 0) {processEvent(buffer.slice(0, end)); buffer = buffer.slice(end + 2);}
      if (done) break;
    }
    if (!completed) throw new Error("问答连接已结束，尚未收到完整回答，请重试。");
  } catch (error) {showError(error);}
  finally {state.busy = false; $("#ask-button").disabled = false; $("#ask-button").textContent = "检索并回答 ↗";}
}

const svgNS = "http://www.w3.org/2000/svg";
function svgEl(tag, attributes, text) {const node = document.createElementNS(svgNS, tag); for (const [key, value] of Object.entries(attributes || {})) node.setAttribute(key, value); if (text !== undefined) node.textContent = text; return node;}
function short(text, size) {return text.length > size ? text.slice(0, size - 1) + "…" : text;}
let viewBox = {x: 0, y: 0, w: 1160, h: 760};
function applyView() {$("#knowledge-graph").setAttribute("viewBox", `${viewBox.x} ${viewBox.y} ${viewBox.w} ${viewBox.h}`);}
function resetGraph() {
  const papers = new Set((state.graph?.nodes || []).map(node => node.paper_id)).size;
  const height = state.graphMode === "paths" ? Math.max(600, (state.graph?.trajectories.length || 1) * 170 + 90) : Math.max(760, Math.ceil(papers / 3) * 600 + 80);
  viewBox = {x: 0, y: 0, w: 1160, h: height};
  $("#knowledge-graph").style.height = `${Math.max(660, height * $("#knowledge-graph").clientWidth / 1160)}px`;
  applyView();
}

async function loadGraph() {
  const selectedPaper = $("#graph-paper").value;
  const selectedDomain = $("#graph-domain").value;
  const params = new URLSearchParams();
  params.set("limit", "360");
  params.set("trajectory_limit", "60");
  if (selectedPaper) {
    params.append("paper_ids", selectedPaper);
  } else if (selectedDomain) {
    params.set("domain_id", selectedDomain);
  }
  state.graph = await api(`/api/graph?${params}`);
  drawGraph();
}

function graphDetail(item, isEdge = false) {
  const root = $("#graph-detail");
  root.replaceChildren();
  root.append(
    el("h2", "", isEdge ? item.relation : item.label),
    el("p", "muted", `${paperName(item.paper_id)} · ${isEdge ? statusNames[item.status] || item.status : (roleDisplay[item.node_type] || item.node_type)}`),
  );
  if (item.properties?.meaning) root.append(el("p", "muted", item.properties.meaning));
  if (item.properties?.status) root.append(el("p", "muted", `证据状态：${statusNames[item.properties.status] || item.properties.status}`));
  const trajectory = state.graph.trajectories.find(path => path.id === item.properties?.path_id || path.edge_ids.includes(item.id));
  if (trajectory) {
    root.append(el("h3", "muted", "MARS 机制与实验条件"));
    if (trajectory.statement) root.append(el("p", "muted", trajectory.statement));
    for (const condition of trajectory.conditions || []) root.append(el("p", "muted", "条件：" + (typeof condition === "string" ? condition : condition.text)));
    for (const gap of trajectory.gaps || []) root.append(el("p", "muted", gap));
  }
  const ids = new Set(item.evidence_ids || item.properties?.evidence_ids || []);
  if (!isEdge) for (const edge of state.graph.edges) if (edge.source === item.id || edge.target === item.id) edge.evidence_ids.forEach(id => ids.add(id));
  root.append(el("p", "muted", `${ids.size} 条原文记录关联到此${isEdge ? "关系" : "节点"}。`));
  for (const id of [...ids].slice(0, 12)) {const row = el("div", "node-source"), button = el("button", "", id + " ↗"); button.addEventListener("click", () => showEvidence(id)); row.append(button); root.append(row);}
  if (ids.size > 12) root.append(el("p", "muted", "当前列出前 12 条来源。"));
  root.append(el("div", "detail-note", "图中连接按论文独立保留。跨论文对比须经实验条件兼容性门控 G(i,j) 核验。"));
}

function drawGraph() {
  const graph = state.graph, svg = $("#knowledge-graph");
  svg.replaceChildren();
  const defs = svgEl("defs"), marker = svgEl("marker", {id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse"});
  marker.append(svgEl("path", {d: "M 0 0 L 10 5 L 0 10 z", fill: "#9cabcb"}));
  defs.append(marker); svg.append(defs);
  const totalPaths = graph.total_trajectories ?? graph.trajectories.length;
  $("#graph-count").textContent = `${graph.trajectories.length}/${totalPaths} 条路径 · ${graph.nodes.length} 节点${graph.truncated ? " · 可按领域/论文精筛" : ""}`;
  const nodeMap = new Map(graph.nodes.map(node => [node.id, node]));
  if (state.graphMode === "paths") {
    if (!graph.trajectories.length) svg.append(svgEl("text", {x: 580, y: 260, "text-anchor": "middle", fill: "#8f9bb2", "font-size": 17}, "当前文献没有带原文锚点的 MARS 路径，可切换至全部实体。"));
    graph.trajectories.forEach((path, index) => {
      const y = 115 + index * 170;
      svg.append(svgEl("text", {x: 48, y: y - 43, class: "path-status"}, `${short(paperName(path.paper_id), 48)} · ${path.schema_name} · ${statusNames[path.status] || path.status}`));
      const positions = new Map();
      path.node_ids.forEach((id, column) => positions.set(id, {x: 165 + column * 275, y}));
      for (const id of path.edge_ids) {
        const edge = graph.edges.find(item => item.id === id); if (!edge) continue;
        const from = positions.get(edge.source), to = positions.get(edge.target); if (!from || !to) continue;
        const line = svgEl("line", {x1: from.x + 111, y1: y, x2: to.x - 116, y2: y, stroke: "#b6c3de", "stroke-width": 1.5, "marker-end": "url(#arrow)", class: "graph-edge"});
        line.addEventListener("click", () => graphDetail(edge, true)); svg.append(line);
      }
      for (const id of path.node_ids) {
        const node = nodeMap.get(id); if (!node) continue; const pos = positions.get(id), color = colors[node.node_type] || "#8799bb";
        const group = svgEl("g", {class: "graph-node", tabindex: 0, role: "button", "aria-label": node.label});
        group.append(svgEl("rect", {x: pos.x - 110, y: y - 31, width: 220, height: 62, rx: 8, fill: "#fff", stroke: color, "stroke-opacity": .6}));
        group.append(svgEl("text", {x: pos.x, y: y - 7, "text-anchor": "middle", fill: color, "font-size": 12}, node.node_type));
        group.append(svgEl("text", {x: pos.x, y: y + 15, "text-anchor": "middle", fill: "#53647e", "font-size": 15, "font-weight": 500}, short(node.label, 24)), svgEl("title", {}, node.label));
        group.addEventListener("click", () => graphDetail(node));
        group.addEventListener("keydown", event => {if (event.key === "Enter") graphDetail(node);});
        svg.append(group);
      }
    });
  } else {
    const papers = [...new Set(graph.nodes.map(node => node.paper_id))].slice(0, 24), positions = new Map();
    papers.forEach((paper, index) => {
      const columns = Math.min(3, papers.length), row = Math.floor(index / columns), column = index % columns;
      const center = {x: (column + .5) * 1160 / columns, y: 335 + row * 600};
      const nodes = graph.nodes.filter(node => node.paper_id === paper), entities = nodes.filter(node => node.node_type !== "Paper");
      const radius = Math.min(245, 1160 / columns * .39);
      svg.append(svgEl("text", {x: center.x, y: 55 + row * 600, "text-anchor": "middle", class: "path-status"}, short(paperName(paper), 40)));
      entities.forEach((node, i) => {const angle = i / Math.max(1, entities.length) * Math.PI * 2 - Math.PI / 2; positions.set(node.id, {x: center.x + Math.cos(angle) * radius, y: center.y + Math.sin(angle) * 250});});
      nodes.filter(node => node.node_type === "Paper").forEach(node => positions.set(node.id, center));
    });
    for (const edge of graph.edges) {const from = positions.get(edge.source), to = positions.get(edge.target); if (!from || !to) continue; const line = svgEl("line", {x1: from.x, y1: from.y, x2: to.x, y2: to.y, stroke: edge.relation === "DISCUSSES" ? "#e4eaf4" : "#bdc9e2", "stroke-width": 1, class: "graph-edge"}); line.addEventListener("click", () => graphDetail(edge, true)); svg.append(line);}
    for (const node of graph.nodes) {const pos = positions.get(node.id); if (!pos) continue; const group = svgEl("g", {class: "graph-node", tabindex: 0, role: "button", "aria-label": node.label}); group.append(svgEl("circle", {cx: pos.x, cy: pos.y, r: node.node_type === "Paper" ? 13 : 6, fill: colors[node.node_type] || "#9daec7", stroke: "white", "stroke-width": 2})); group.append(svgEl("text", {x: pos.x, y: pos.y + 23, "text-anchor": "middle", class: "node-label"}, short(node.node_type === "Paper" ? paperName(node.paper_id) : node.label, 20)), svgEl("title", {}, `${node.label} · ${node.node_type}`)); group.addEventListener("click", () => graphDetail(node)); group.addEventListener("keydown", event => {if (event.key === "Enter") graphDetail(node);}); svg.append(group);}
  }
  resetGraph();
}

let pan = null;
$("#knowledge-graph").addEventListener("pointerdown", event => {if (event.target.closest(".graph-node,.graph-edge")) return; pan = {x: event.clientX, y: event.clientY, initial: {...viewBox}}; event.currentTarget.setPointerCapture(event.pointerId);});
$("#knowledge-graph").addEventListener("pointermove", event => {if (!pan) return; const rect = event.currentTarget.getBoundingClientRect(); viewBox.x = pan.initial.x - (event.clientX - pan.x) * viewBox.w / rect.width; viewBox.y = pan.initial.y - (event.clientY - pan.y) * viewBox.h / rect.height; applyView();});
$("#knowledge-graph").addEventListener("pointerup", () => {pan = null;});
$("#knowledge-graph").addEventListener("pointercancel", () => {pan = null;});
$("#knowledge-graph").addEventListener("wheel", event => {event.preventDefault(); const factor = event.deltaY > 0 ? 1.12 : .89; if (viewBox.w * factor < 280 || viewBox.w * factor > 4200) return; const rect = event.currentTarget.getBoundingClientRect(), x = (event.clientX - rect.left) / rect.width, y = (event.clientY - rect.top) / rect.height; viewBox.x += viewBox.w * x * (1 - factor); viewBox.y += viewBox.h * y * (1 - factor); viewBox.w *= factor; viewBox.h *= factor; applyView();}, {passive: false});

function chooseFiles(files) {state.files = Array.from(files); $("#upload-message").textContent = state.files.length ? state.files.map(file => file.name).join("、") : "尚未选择文件";}
async function upload(event) {
  event.preventDefault(); const message = $("#upload-message"), button = $("#upload-button");
  try {
    if (!state.files.length) throw new Error("请先选择 PDF 文件。");
    if (state.files.length > 5) throw new Error("每次最多导入 5 篇 PDF。");
    if (state.files.some(file => !file.name.toLowerCase().endsWith(".pdf") || file.size > 30 * 1024 * 1024)) throw new Error("请选择不超过 30 MB 的 PDF 文件。");
    button.disabled = true; const form = new FormData(); state.files.forEach(file => form.append("files", file)); form.append("kind", $("#document-kind").value);
    message.textContent = "正在上传并解析文献、图片与 MARS 路径…";
    const job = await api("/api/import", {method: "POST", body: form});
    while (true) {
      const progress = await api(`/api/import/${encodeURIComponent(job.job_id)}`);
      if (progress.status === "failed") throw new Error(progress.error);
      if (progress.status === "completed") {message.textContent = "文献已入库，MARS 路径与多模态图像索引已更新。"; state.files = []; $("#pdf-files").value = ""; await refresh(); break;}
      await new Promise(resolve => setTimeout(resolve, 900));
    }
  } catch (error) {message.textContent = error.message;}
  finally {button.disabled = false;}
}

document.querySelectorAll(".nav-button").forEach(button => button.addEventListener("click", () => setTab(button.dataset.tab)));
$("#select-all").addEventListener("click", () => {filteredScopePapers().forEach(p => state.selected.add(p.id)); renderScope();});
$("#clear-scope").addEventListener("click", () => {filteredScopePapers().forEach(p => state.selected.delete(p.id)); renderScope();});
$("#scope-domain").addEventListener("change", () => {state.scopeLimit = 60; renderScope();});
$("#scope-search").addEventListener("input", () => {state.scopeLimit = 60; renderScope();});
$("#library-domain").addEventListener("change", () => {state.libraryPage = 1; renderLibrary();});
$("#library-search").addEventListener("input", () => {state.libraryPage = 1; renderLibrary();});
$("#page-prev").addEventListener("click", () => {if (state.libraryPage > 1) {state.libraryPage--; renderLibrary();}});
$("#page-next").addEventListener("click", () => {state.libraryPage++; renderLibrary();});
$("#tab-ev").addEventListener("click", () => {$("#tab-ev").classList.add("active"); $("#tab-fig").classList.remove("active"); $("#evidence-list").classList.remove("hidden"); $("#asset-list").classList.add("hidden");});
$("#tab-fig").addEventListener("click", () => {$("#tab-fig").classList.add("active"); $("#tab-ev").classList.remove("active"); $("#asset-list").classList.remove("hidden"); $("#evidence-list").classList.add("hidden");});
$("#question-form").addEventListener("submit", ask);
$("#question").addEventListener("keydown", event => {if ((event.ctrlKey || event.metaKey) && event.key === "Enter") $("#question-form").requestSubmit();});
document.querySelectorAll("[data-question]").forEach(button => button.addEventListener("click", () => {$("#question").value = button.dataset.question; $("#question").focus();}));
$("#close-dialog").addEventListener("click", () => $("#evidence-dialog").close());
$("#show-paths").addEventListener("click", () => {state.graphMode = "paths"; $("#show-paths").classList.add("active"); $("#show-entities").classList.remove("active"); if (state.graph) drawGraph();});
$("#show-entities").addEventListener("click", () => {state.graphMode = "entities"; $("#show-entities").classList.add("active"); $("#show-paths").classList.remove("active"); if (state.graph) drawGraph();});
$("#graph-reset").addEventListener("click", resetGraph);
$("#graph-domain").addEventListener("change", () => {syncGraphPaperSelect(); loadGraph().catch(showError);});
$("#graph-paper").addEventListener("change", () => loadGraph().catch(showError));
$("#pdf-files").addEventListener("change", event => chooseFiles(event.target.files));
$("#upload-form").addEventListener("submit", upload);
for (const type of ["dragover", "dragleave", "drop"]) $("#upload-box").addEventListener(type, event => {event.preventDefault(); $("#upload-box").classList.toggle("dragging", type === "dragover"); if (type === "drop") chooseFiles(event.dataTransfer.files);});
refresh().catch(error => {$("#connection").textContent = "论文服务未连接"; showError(error);});
