/* ── analysis/server/ui/console.js ──
 * Server-side multi-role console: identity comes from the signed bearer token,
 * roles and permissions come from the server, and every read is a projected
 * view_task response (P-01). The client never constructs a role selector or a
 * contract object of its own.
 */
(() => {
  "use strict";

  const C = {
    token: sessionStorage.getItem("organoid_token") || "",
    me: null,
    tasks: [],
    taskId: "",
    sampleId: "",
    view: null,
    chainValid: null,
  };

  const DEFAULT_PAYLOAD = JSON.stringify({
    format: "organoid-geometry-v1",
    width: 200,
    height: 200,
    instances: [
      { id: "i1", class_key: "organoid", rect: [10, 10, 50, 50] },
    ],
  }, null, 2);

  const $ = (id) => document.getElementById(id);
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
  const fmt = (v) => (v === undefined || v === null ? "—" : typeof v === "object" ? JSON.stringify(v) : String(v));

  let toastTimer = null;
  function toast(msg, bad = false) {
    const el = $("toast");
    el.textContent = msg;
    el.className = "show" + (bad ? " bad" : "");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.className = ""; }, 4200);
  }

  async function api(path, opts = {}) {
    const headers = { ...(opts.headers || {}) };
    if (C.token) headers.Authorization = "Bearer " + C.token;
    if (opts.body && !headers["Content-Type"]) headers["Content-Type"] = "application/json";
    const resp = await fetch(path, { ...opts, headers });
    const text = await resp.text();
    let data;
    try { data = JSON.parse(text); } catch { data = text; }
    if (!resp.ok) {
      if (resp.status === 401) { logout(true); }
      const detail = typeof data === "object" ? (data.detail || JSON.stringify(data)) : text;
      const err = new Error(`${resp.status} ${detail}`);
      err.status = resp.status;
      throw err;
    }
    return data;
  }

  function logout(silent = false) {
    C.token = "";
    C.me = null;
    C.view = null;
    sessionStorage.removeItem("organoid_token");
    $("loginView").classList.remove("hidden");
    $("workbench").classList.add("hidden");
    $("btnLogout").classList.add("hidden");
    $("identity").textContent = "未登录";
    if (!silent) toast("已登出");
  }

  function renderIdentity() {
    const roles = C.me.platform_roles.join(", ") || "(无平台角色)";
    $("identity").textContent = `${C.me.actor_id} · 平台角色 [${roles}] · 任务视图角色 ${C.view?.viewer?.role || "—"}`;
  }

  function kv(pairs) {
    return `<div class="kv">${pairs.map(([k, v]) => (
      `<div><span>${esc(k)}</span><b>${esc(fmt(v))}</b></div>`
    )).join("")}</div>`;
  }

  function stateClass(state) {
    if (["in_dataset", "passed", "approved"].includes(state)) return "ok";
    if (["needs_improvement", "rejected", "failed"].includes(state)) return "bad";
    if (state && state.startsWith("awaiting")) return "warn";
    return "";
  }

  function renderTasks() {
    $("taskTabs").innerHTML = C.tasks.length
      ? C.tasks.map((t) => `<button class="${t === C.taskId ? "active" : ""}" data-task="${esc(t)}">${esc(t)}</button>`).join("")
      : '<span class="empty">当前账号没有可访问任务</span>';
    $("taskTabs").querySelectorAll("button[data-task]").forEach((btn) => {
      btn.onclick = () => { C.taskId = btn.dataset.task; C.sampleId = ""; refreshTask(); };
    });
  }

  function renderOverview() {
    if (!C.view) { $("overview").innerHTML = ""; return; }
    const t = C.view.task;
    $("overview").innerHTML = `
      <h2>任务概览 · 投影阶段 <code>${esc(C.view.stage)}</code></h2>
      ${kv([
        ["任务 ID", t.id],
        ["模板", t.template],
        ["任务状态", t.state],
        ["冗余 N", t.redundancy_n],
        ["样本数", t.sample_count],
        ["截止时间", t.deadline],
        ["规则集", t.protocol?.id],
        ["规则版本 / 哈希", `${t.protocol?.version} / ${String(t.protocol?.hash || "").slice(0, 12)}`],
        ["标签体系", t.protocol?.taxonomy_name],
      ])}`;
  }

  function revisionTable(rows) {
    if (!rows || !rows.length) return '<p class="empty">无可见修订</p>';
    return `<table><thead><tr><th>ID</th><th>作者</th><th>版本</th><th>盲读</th><th>载荷哈希</th></tr></thead><tbody>${
      rows.map((r) => `<tr><td><code>${esc(r.id)}</code></td><td>${esc(r.author_id)}</td><td>${esc(r.revision_no)}</td><td>${r.is_blind_read ? "是" : "否"}</td><td><code>${esc(String(r.payload_hash || "").slice(0, 14))}</code></td></tr>`).join("")
    }</tbody></table>`;
  }

  function renderSamples() {
    if (!C.view) { $("samples").innerHTML = ""; return; }
    const samples = C.view.samples || [];
    if (!samples.length) { $("samples").innerHTML = '<div class="card"><p class="empty">无样本</p></div>'; return; }
    if (!C.sampleId || !samples.some((s) => s.id === C.sampleId)) C.sampleId = samples[0].id;
    $("samples").innerHTML = samples.map((s) => {
      const selected = s.id === C.sampleId;
      const items = [];
      if (s.assignment) items.push(`<h3>本人分配</h3>${kv([["角色", s.assignment.role], ["状态", s.assignment.state], ["提交时间", s.assignment.submitted_at]])}`);
      if (s.progress) items.push(`<h3>盲读进度</h3>${kv([["已提交", s.progress.submitted], ["要求", s.progress.required]])}`);
      if (s.stratum) items.push(`<h3>分层</h3>${kv([["层", s.stratum.stratum], ["规则版本", s.stratum.rule_version]])}`);
      if (s.model_rank) items.push(`<h3>模型排序</h3>${kv([["模型", `${s.model_rank.model_id}@${s.model_rank.model_version}`], ["排序", s.model_rank.ranking], ["置信度", s.model_rank.confidence]])}`);
      if (s.disagreement) {
        const snap = s.disagreement.metric_snapshot || {};
        const alpha = snap.agreement?.alpha ?? snap.alpha;
        items.push(`<h3>分歧快照</h3>${kv([
          ["争议度", s.disagreement.controversy_score],
          ["Krippendorff α", alpha?.alpha ?? alpha],
          ["指标版本", snap.metrics_version],
          ["争议度 profile", snap.controversy_profile],
        ])}`);
      }
      if (s.adjudication) items.push(`<h3>首席裁决</h3>${kv([
        ["选定修订", s.adjudication.selected_revision_id],
        ["理由码", s.adjudication.reason_code],
        ["理由正文", s.adjudication.reason_text],
        ["签名含义", s.adjudication.signature_meaning],
      ])}`);
      if (s.cosign) items.push(`<h3>条件复核（仅本人记录）</h3>${kv([
        ["触发规则", s.cosign.trigger_rule],
        ["独立选择", s.cosign.blind_choice],
        ["已锁定", s.cosign.blind_choice_locked_at],
        ["已揭示", s.cosign.revealed_at],
        ["结论", s.cosign.verdict],
      ])}`);
      return `<article class="sample" data-sample="${esc(s.id)}" style="${selected ? "border-color:var(--accent);box-shadow:0 0 0 1px var(--accent)" : ""}">
        <div class="sample-hd">
          <b>${esc(s.id)}</b>
          <span class="state ${stateClass(s.state)}">${esc(s.state)}</span>
          <span class="chip">${esc(s.stage)}</span>
          <span class="chip">${(s.revisions || []).length} 份可见修订</span>
        </div>
        <h3>可见修订（${(s.revisions || []).length}）</h3>
        ${revisionTable(s.revisions)}
        ${items.join("")}
      </article>`;
    }).join("");
    $("samples").querySelectorAll("article[data-sample]").forEach((el) => {
      el.onclick = () => { C.sampleId = el.dataset.sample; renderSamples(); renderActions(); };
    });
  }

  function submitAction(label, path, body, method = "POST") {
    const btn = document.createElement("button");
    btn.className = "primary";
    btn.textContent = label;
    btn.onclick = async () => {
      try {
        const resolved = typeof body === "function" ? body() : body;
        const data = await api(path, { method, body: resolved === undefined ? undefined : JSON.stringify(resolved) });
        toast(`${label}：服务端已接受`);
        await refreshTask();
        if (data && (data.passed !== undefined || data.failures)) {
          toast(`${label}：passed=${data.passed}，失败维度 ${(data.failures || []).length} 项`);
        }
      } catch (err) {
        toast(`${label} 被拒绝：${err.message}`, true);
      }
    };
    return btn;
  }

  function renderActions() {
    const box = $("actionBody");
    box.innerHTML = "";
    if (!C.view) return;
    const s = (C.view.samples || []).find((x) => x.id === C.sampleId);
    if (!s) return;
    const base = `/api/v1/tasks/${encodeURIComponent(C.taskId)}/samples/${encodeURIComponent(s.id)}`;
    const role = C.view.viewer.role;
    const row = document.createElement("div");
    row.className = "action-row";
    box.insertAdjacentHTML("afterbegin", `<p class="hint">当前样本 <code>${esc(s.id)}</code> · 服务端视图角色 <code>${esc(role)}</code></p>`);

    if (s.state === "in_blind_read" && ["domain_expert", "annotator"].includes(role)) {
      const payload = document.createElement("textarea");
      payload.value = DEFAULT_PAYLOAD;
      box.appendChild(Object.assign(document.createElement("div"), { className: "field" }));
      box.lastChild.innerHTML = "<label>盲读几何载荷（organoid-geometry-v1）</label>";
      box.lastChild.appendChild(payload);
      row.appendChild(submitAction("提交盲读", `${base}/submit`, () => ({ payload: parsePayload(payload) })));
    }
    if (["in_review", "awaiting_adjudication", "needs_improvement"].includes(s.state) && ["domain_expert", "annotator"].includes(role) && s.assignment) {
      const payload = document.createElement("textarea");
      payload.value = DEFAULT_PAYLOAD;
      const field = document.createElement("div");
      field.className = "field";
      field.innerHTML = "<label>补充修订载荷</label>";
      field.appendChild(payload);
      box.appendChild(field);
      row.appendChild(submitAction("提交补充修订", `${base}/supplement`, () => ({ payload: parsePayload(payload) })));
    }
    if (s.state === "in_blind_read" && role === "project_owner") {
      row.appendChild(submitAction("揭示", `${base}/reveal`));
    }
    if (s.state === "awaiting_adjudication" && role === "project_owner") {
      row.appendChild(submitAction("申请仲裁", `${base}/request-adjudication`));
    }
    if (s.state === "awaiting_adjudication" && role === "chief_expert") {
      const revIds = (s.revisions || []).map((r) => r.id);
      const chosen = document.createElement("input");
      chosen.value = revIds[0] || "";
      const reason = document.createElement("input");
      reason.value = "boundary_quality";
      const text = document.createElement("input");
      text.value = "采纳边界更清晰的修订。";
      const sig = document.createElement("input");
      sig.value = "采纳领域专家修订";
      for (const [label, input] of [
        ["选定修订 ID", chosen], ["理由码 (reason_code)", reason],
        ["理由正文", text], ["签名含义", sig],
      ]) {
        const field = document.createElement("div");
        field.className = "field";
        field.innerHTML = `<label>${label}</label>`;
        field.appendChild(input);
        box.appendChild(field);
      }
      row.appendChild(submitAction("签署裁决", `${base}/adjudicate`, () => ({
        selected_revision_id: chosen.value,
        reason_code: reason.value,
        reason_text: text.value,
        signature_meaning: sig.value,
      })));
    }
    if (s.state === "awaiting_cosign" && role === "cosigner") {
      const choice = document.createElement("input");
      choice.value = s.cosign?.blind_choice || "";
      const field = document.createElement("div");
      field.className = "field";
      field.innerHTML = "<label>独立选择修订 ID（锁定后不可更改）</label>";
      field.appendChild(choice);
      box.appendChild(field);
      row.appendChild(submitAction("锁定独立选择", `${base}/cosign/lock`, () => ({ choice: choice.value })));
      row.appendChild(submitAction("揭示首席结论", `${base}/cosign/reveal`));
      const verdict = document.createElement("input");
      verdict.value = "approve";
      const vf = document.createElement("div");
      vf.className = "field";
      vf.innerHTML = "<label>复核结论 (approve / dissent)</label>";
      vf.appendChild(verdict);
      box.appendChild(vf);
      row.appendChild(submitAction("提交复核结论", `${base}/cosign/decide`, () => ({ verdict: verdict.value })));
    }
    if (s.state === "adjudicated" && role === "project_owner") {
      row.appendChild(submitAction("执行入库门槛", `${base}/admit-to-dataset`));
    }
    box.appendChild(row);
    if (!row.children.length) box.insertAdjacentHTML("beforeend", '<p class="empty">当前角色与状态下无可发起动作</p>');
  }

  function parsePayload(textarea) {
    try { return JSON.parse(textarea.value); }
    catch (err) { throw new Error("载荷不是合法 JSON：" + err.message); }
  }

  async function renderAux() {
    const base = `/api/v1/tasks/${encodeURIComponent(C.taskId)}`;
    for (const [body, path] of [
      ["matrixBody", `${base}/matrix`],
      ["auditBody", `${base}/audit`],
    ]) {
      try {
        const data = await api(path);
        if (body === "matrixBody") {
          const rows = data.rows || [];
          $(body).innerHTML = rows.length
            ? `<table><thead><tr><th>样本</th><th>争议度</th><th>数量</th></tr></thead><tbody>${rows.map((r) =>
                `<tr><td><code>${esc(r.sample_id)}</code></td><td>${esc(fmt(r.controversy_score))}</td><td>${esc(fmt(r.sample_count ?? r.pair_count ?? "—"))}</td></tr>`
              ).join("")}</tbody></table>`
            : '<p class="empty">暂无矩阵行</p>';
        } else {
          $(body).innerHTML = kv([
            ["实体校验", data.corrupt?.length ? `损坏 ${data.corrupt.length}` : "通过"],
            ["审计链有效", data.chain?.valid],
            ["区块数", data.chain?.length ?? data.chain?.blocks],
          ]);
        }
      } catch (err) {
        $(body).innerHTML = `<p class="empty">服务端拒绝访问（${err.status}）</p>`;
      }
    }
    const exportBox = $("exportBody");
    if (C.me?.platform_roles?.includes("project_owner")) {
      exportBox.innerHTML = '<p class="hint">训练导出经过 ExchangeEnvelope.verify 与 check_training_export 双闸门。</p>';
      const btn = document.createElement("button");
      btn.className = "primary";
      btn.textContent = "下载训练导出";
      btn.onclick = async () => {
        try {
          const resp = await fetch(`${base}/export`, { headers: { Authorization: "Bearer " + C.token } });
          if (!resp.ok) { toast(`导出被拒绝：${resp.status} ${await resp.text()}`, true); return; }
          const blob = await resp.blob();
          const a = document.createElement("a");
          a.href = URL.createObjectURL(blob);
          a.download = `${C.taskId}-training-export.json`;
          a.click();
          URL.revokeObjectURL(a.href);
          toast("训练导出已下载");
        } catch (err) { toast("导出失败：" + err.message, true); }
      };
      exportBox.appendChild(btn);
    } else {
      exportBox.innerHTML = '<p class="empty">仅 PROJECT_OWNER 可下载训练导出</p>';
    }
  }

  function openDrawer() {
    const txt = JSON.stringify(C.view || {}, null, 2);
    $("jsonBody").textContent = txt;
    $("jsonBytes").textContent = (txt.length / 1024).toFixed(1) + " KB";
    $("drawer").classList.add("open");
  }

  async function refreshTask() {
    if (!C.taskId) {
      C.view = null;
      renderOverview(); renderSamples(); renderActions();
      $("matrixBody").innerHTML = ""; $("auditBody").innerHTML = ""; $("exportBody").innerHTML = "";
      return;
    }
    C.view = await api(`/api/v1/tasks/${encodeURIComponent(C.taskId)}/view`);
    renderIdentity();
    renderTasks();
    renderOverview();
    renderSamples();
    renderActions();
    await renderAux();
  }

  async function boot() {
    try {
      const [me, health, list] = await Promise.all([
        api("/api/v1/me"), api("/health"), api("/api/v1/tasks"),
      ]);
      C.me = me;
      C.chainValid = health.chain_valid;
      $("chainChip").textContent = health.chain_valid ? "审计链有效" : "审计链异常";
      $("chainChip").className = "chip " + (health.chain_valid ? "ok" : "bad");
      C.tasks = list.tasks || [];
      if (!C.tasks.includes(C.taskId)) C.taskId = C.tasks[0] || "";
      $("loginView").classList.add("hidden");
      $("workbench").classList.remove("hidden");
      $("btnLogout").classList.remove("hidden");
      renderIdentity();
      await refreshTask();
    } catch (err) {
      toast("初始化失败：" + err.message, true);
      logout(true);
    }
  }

  $("loginForm").onsubmit = async (e) => {
    e.preventDefault();
    $("loginErr").textContent = "";
    try {
      const resp = await fetch("/auth/token", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: $("username").value, password: $("password").value }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "登录失败");
      C.token = data.access_token;
      sessionStorage.setItem("organoid_token", C.token);
      await boot();
    } catch (err) {
      $("loginErr").textContent = err.message;
    }
  };
  $("btnLogout").onclick = () => logout();
  $("btnRefresh").onclick = async () => {
    try {
      const list = await api("/api/v1/tasks");
      C.tasks = list.tasks || [];
      await refreshTask();
      toast("已刷新");
    } catch (err) { toast(err.message, true); }
  };
  $("btnJson").onclick = openDrawer;
  $("btnJsonClose").onclick = () => $("drawer").classList.remove("open");

  if (C.token) boot();
})();
