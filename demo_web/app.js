/* 电商评论情感分析 · 工作台前端逻辑 */
(function () {
  "use strict";

  const OFFLINE = !!window.OFFLINE;
  const state = {
    runs: [],
    defaultRun: null,
    data: null,
    jobId: null,
    pollTimer: null,
    section: "data",
  };

  const SAMPLES = [
    "这款手机用了一个月了，电池续航特别棒，拍照也很清晰，系统流畅，非常满意！",
    "质量太差了，收到货就发现外壳有划痕，客服还一直推脱，再也不会买了。",
    "酒店房间太小，性价比不是很好，越靠北，没有办法，南方酒店性价比好！",
    "东西还可以，就是物流慢了点，一般吧。",
  ];
  const SAMPLE_TAGS = ["示例·正面", "示例·负面", "示例·转折", "示例·短句"];

  const ARCHES = {
    textcnn: {
      title: "TextCNN",
      summary: [
        "Embedding(vocab_size, 128, padding_idx=0)",
        "Conv1d(128 → 100, kernel=3) + ReLU + 时间维最大池化",
        "Conv1d(128 → 100, kernel=4) + ReLU + 时间维最大池化",
        "Conv1d(128 → 100, kernel=5) + ReLU + 时间维最大池化",
        "拼接 300 维 → Dropout(0.5)",
        "Linear(300 → 2)",
      ].join("\n"),
      note: "并行多尺度卷积抓局部 n-gram 组合，时间维取最大消除长度差异，本机推理最快。",
    },
    bilstm: {
      title: "BiLSTM",
      summary: [
        "Embedding(vocab_size, 128, padding_idx=0)",
        "pack_padded_sequence 跳过补零位置",
        "LSTM(128 → 128, bidirectional=True, batch_first=True)",
        "取末层正向 h_n[-2] 与反向 h_n[-1] 拼接 → 256 维",
        "Dropout(0.5) → Linear(256 → 2)",
      ].join("\n"),
      note: "双向循环编码整句上下文，用最后时刻隐状态代表句子，参数量比 TextCNN 略多。",
    },
    bilstm_attn: {
      title: "BiLSTM + Attention",
      summary: [
        "Embedding(vocab_size, 128, padding_idx=0)",
        "LSTM(128 → 128, bidirectional=True, batch_first=True)",
        "加性注意力：score = Linear(256 → 1)，对时间步做 softmax",
        "context = Σ softmax(score) · h_t → 256 维",
        "Dropout(0.5) → Linear(256 → 2)",
        "forward(x, return_attn=True) 额外返回逐词权重",
      ].join("\n"),
      note: "对全部时间步加权池化，权重可直接解释为「模型在看哪些词」，是本项目可解释性分析的来源。",
    },
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  // ------------------------------------------------------------ 通用工具
  async function api(path, options) {
    const resp = await fetch(path, Object.assign({
      headers: { "Content-Type": "application/json" },
    }, options || {}));
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok && !data.error && !data.reason) {
      throw new Error("请求失败：" + resp.status);
    }
    return data;
  }

  function pct(v) {
    if (v === null || v === undefined || isNaN(v)) return "—";
    return (v * 100).toFixed(2) + "%";
  }

  function fixed(v, n) {
    if (v === null || v === undefined || isNaN(v)) return "—";
    return Number(v).toFixed(n === undefined ? 4 : n);
  }

  function mb(bytes) {
    if (!bytes) return "—";
    return (bytes / 1024 / 1024).toFixed(2) + " MB";
  }

  function statCards(container, items) {
    container.innerHTML = items.map((it) => `
      <div class="stat${it.warn ? " warn" : ""}">
        <div class="stat-value">${it.value}</div>
        <div class="stat-label">${it.label}</div>
        ${it.sub ? `<div class="stat-sub">${it.sub}</div>` : ""}
      </div>`).join("");
  }

  // ------------------------------------------------------------ 左侧导航
  function switchSection(name, opts) {
    const target = $("#section-" + name) || $('[data-section="' + name + '"]');
    if (!target) return;
    state.section = name;
    $$(".process-card").forEach((s) => s.classList.toggle("active", s === target));
    target.removeAttribute("hidden");
    $$("[data-section-button]").forEach((b) => {
      if (b.dataset.sectionButton === name) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    });
    if (location.hash !== "#" + name) {
      history.replaceState(null, "", "#" + name);
    }
    if (name === "evaluation") { loadRuns(); }
    if (name === "models") { renderModels(); }
    if (name === "configuration") { renderConfig(); }
    if (opts && opts.scroll) window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function initSections() {
    const initial = (location.hash || "").replace("#", "") || "data";
    switchSection($('[data-section="' + initial + '"]') ? initial : "data");
  }

  // ------------------------------------------------------------ 数据管理
  function renderSamples() {
    const box = $("#sample-preview");
    if (!box) return;
    box.innerHTML = SAMPLES.map((text, i) => `
      <div class="sample-card">
        <b>${SAMPLE_TAGS[i]}</b>
        <p>${text}</p>
        <button class="btn ghost" data-sample="${i}">送入推理预测</button>
      </div>`).join("");
  }

  async function loadState() {
    let payload;
    if (OFFLINE) {
      payload = await fetch("workbench.json").then((r) => r.json()).catch(() => ({ runs: [], data: null }));
    } else {
      payload = await api("/api/state");
    }
    state.runs = payload.runs || [];
    state.defaultRun = payload.default_run || (state.runs[0] && state.runs[0].name) || null;
    state.data = payload.data || null;

    $("#pill-device").textContent = OFFLINE ? "静态展示页" : "本地服务已连接";
    $("#pill-data").textContent = state.data && state.data.ready ? "数据已就绪" : "数据未就绪";
    $("#pill-model").textContent = state.runs.length ? `已有 ${state.runs.length} 条训练记录` : "尚无训练记录";
    $("#sidebar-runtime").textContent = (OFFLINE ? "静态展示页（无后端）" : "本机服务 · 端口 8765")
      + " · 训练记录 " + state.runs.length + " 条";

    renderPrepare();
    renderEvalSelectors();
    renderConfig();
    renderModels();
  }

  function renderPrepare() {
    const meta = (state.data && state.data.meta) || {};
    const stats = $("#prepare-stats");
    if (!state.data || !state.data.ready) {
      statCards(stats, [{ value: "未就绪", label: "尚未发现特征缓存", sub: "点击「准备或验证本地数据」生成", warn: true }]);
    } else {
      statCards(stats, [
        { value: (meta.valid_rows || 0).toLocaleString(), label: "有效样本", sub: `原始 ${(meta.raw_rows || 0).toLocaleString()} 条` },
        { value: (meta.vocab_size || 0).toLocaleString(), label: "词表大小", sub: `最小词频 ${meta.min_word_freq || 2}` },
        { value: (meta.train_size || 0).toLocaleString(), label: "训练集", sub: "分层抽样 80%" },
        { value: (meta.val_size || 0).toLocaleString(), label: "验证集", sub: "用于选择最佳轮次" },
        { value: (meta.test_size || 0).toLocaleString(), label: "测试集", sub: "独立评估，不参与训练" },
        { value: meta.max_seq_len || 128, label: "序列长度", sub: "截断 / 补零" },
      ]);
    }

    const splits = meta.train_size ? [
      ["训练集", meta.train_size, meta.label_dist_train],
      ["验证集", meta.val_size, meta.label_dist_val],
      ["测试集", meta.test_size, meta.label_dist_test],
    ] : [];
    $("#split-table").innerHTML = splits.length
      ? `<thead><tr><th>集合</th><th>样本数</th><th>负面</th><th>正面</th></tr></thead><tbody>` +
        splits.map(([n, c, d]) => `<tr><td>${n}</td><td>${c.toLocaleString()}</td>
          <td>${d ? (d["0"] || 0).toLocaleString() : "—"}</td>
          <td>${d ? (d["1"] || 0).toLocaleString() : "—"}</td></tr>`).join("") + "</tbody>"
      : "<tbody><tr><td class='muted'>数据未准备</td></tr></tbody>";

    const cats = meta.category_counts || {};
    const entries = Object.entries(cats).sort((a, b) => b[1] - a[1]);
    $("#cat-table").innerHTML = entries.length
      ? `<thead><tr><th>品类</th><th>样本数</th></tr></thead><tbody>` +
        entries.map(([k, v]) => `<tr><td>${k}</td><td>${v.toLocaleString()}</td></tr>`).join("") + "</tbody>"
      : "<tbody><tr><td class='muted'>数据未准备</td></tr></tbody>";

    const kv = [];
    if (meta.token_length) {
      const t = meta.token_length;
      kv.push(["分词后长度 均值 / 中位数", `${t.mean} / ${t.median}`]);
      kv.push(["P90 / P99 / 最大", `${t.p90} / ${t.p99} / ${t.max}`]);
    }
    if (meta.exempted_stopwords) {
      kv.push(["停用词豁免（情感强度词）", meta.exempted_stopwords.join("、") || "无"]);
    }
    kv.push(["随机种子", meta.seed || 42]);
    $("#prep-kv").innerHTML = kv.map(([k, v]) => `<li><span>${k}</span><b>${v}</b></li>`).join("");

    $("#prep-note").textContent =
      "说明：哈工大停用词表把「一般」「可以」列为停用词，但它们本身携带情感强度信息。本项目在停用词表中豁免这两个词，" +
      "否则含这类词的短评论会在分词后被整体丢弃（历史统计中因此损失约 20 条样本）。";

    $("#fig-len").src = "assets/preprocessing/length_distribution.png";
    $("#fig-cat").src = "assets/preprocessing/category_distribution.png";
  }

  async function doPrepare() {
    const btn = $("#btn-prepare");
    const status = $("#prepare-status");
    btn.disabled = true;
    btn.textContent = "准备中…";
    status.textContent = "正在读取 CSV、分词并划分数据集，首次运行约需 1 分钟…";
    try {
      const res = await api("/api/prepare", { method: "POST", body: "{}" });
      if (res.ok) {
        state.data = { ready: true, meta: res.meta };
        $("#pill-data").textContent = "数据已就绪";
        renderPrepare();
        status.textContent = "数据已就绪：" + (res.meta.valid_rows || 0).toLocaleString() + " 条有效样本。";
      } else {
        status.textContent = "准备失败：" + (res.error || "未知错误");
      }
    } catch (e) {
      status.textContent = "准备失败：" + String(e);
    } finally {
      btn.disabled = false;
      btn.textContent = "准备或验证本地数据";
    }
  }

  // ------------------------------------------------------------ 模型配置
  function renderConfig() {
    const current = ($("#train-model") && $("#train-model").value) || "bilstm_attn";
    $$('input[name="architecture"]').forEach((r) => { r.checked = r.value === current; });
    const info = ARCHES[current] || ARCHES.bilstm_attn;
    $("#arch-summary").textContent = info.title + "\n" + info.summary;

    const rows = Object.keys(ARCHES).map((key) => {
      const same = state.runs.filter((r) => (r.model || "") === key);
      const best = same.slice().sort((a, b) => (b.macro_f1 || 0) - (a.macro_f1 || 0))[0];
      const params = (best && best.param_count) || (same[0] && same[0].param_count);
      return `<tr${key === current ? ' style="background:#f7fafd"' : ""}>
        <td>${ARCHES[key].title}</td>
        <td>${params ? Number(params).toLocaleString() : "—"}</td>
        <td>${best ? pct(best.accuracy) : "—"}</td>
        <td>${best ? fixed(best.macro_f1) : "—"}</td>
        <td>${same.length || 0} 条</td>
      </tr>`;
    }).join("");
    $("#arch-table").innerHTML =
      `<thead><tr><th>架构</th><th>参数量</th><th>已有最佳准确率</th><th>Macro-F1</th><th>训练记录</th></tr></thead>` +
      `<tbody>${rows}</tbody>`;
    $("#arch-note").textContent = info.note + " 参数量按当前词表规模计算，取自对应训练记录的 model_config.json。";
  }

  // ------------------------------------------------------------ 训练管理
  async function startTrain() {
    const mode = $("#train-mode").value;
    const payload = {
      mode: mode,
      model: $("#train-model").value,
      epochs: Number($("#train-epochs").value),
      batch_size: Number($("#train-batch").value),
      learning_rate: Number($("#train-lr").value),
      device: $("#train-device").value,
      run_name: $("#train-run").value.trim() || (mode === "smoke" ? "smoke" : "full"),
    };
    $("#train-log").textContent = "正在启动…";
    $("#btn-train").disabled = true;
    try {
      const res = await api("/api/train", { method: "POST", body: JSON.stringify(payload) });
      if (!res.ok) {
        $("#train-log").textContent = res.error || "启动失败";
        $("#btn-train").disabled = false;
        return;
      }
      state.jobId = res.job_id;
      switchSection("training");
      pollTrain();
    } catch (e) {
      $("#train-log").textContent = String(e);
      $("#btn-train").disabled = false;
    }
  }

  function pollTrain() {
    clearTimeout(state.pollTimer);
    const tick = async () => {
      try {
        const job = await api("/api/train/log?id=" + state.jobId);
        renderTrain(job);
        if (job.status === "running") {
          state.pollTimer = setTimeout(tick, 1000);
        } else {
          $("#btn-train").disabled = false;
          await loadState();
          await loadRuns();
        }
      } catch (e) {
        state.pollTimer = setTimeout(tick, 2000);
      }
    };
    tick();
  }

  function renderTrain(job) {
    const p = job.progress;
    const total = p ? p.total_epochs : 1;
    const done = p ? p.epoch : 0;
    $("#train-bar").style.width = Math.min(100, (done / total) * 100) + "%";

    if (p) {
      statCards($("#train-metrics"), [
        { value: `${p.epoch}/${p.total_epochs}`, label: "进度" },
        { value: fixed(p.train_loss, 4), label: "训练损失" },
        { value: pct(p.val_acc), label: "验证准确率" },
        { value: fixed(p.val_macro_f1, 4), label: "验证 Macro-F1" },
        { value: p.best_epoch, label: "当前最佳轮次" },
        { value: p.epoch_time_sec + "s", label: "本轮耗时" },
      ]);
    }
    const lines = (job.logs || []).slice(-40).join("\n");
    $("#train-log").textContent = lines + (job.status === "done" ? "\n\n训练完成，可在「结果评估」查看独立测试指标。" : "");
    $("#train-log").scrollTop = $("#train-log").scrollHeight;
  }

  // ------------------------------------------------------------ 模型管理
  function renderModels() {
    const table = $("#model-table");
    if (!table) return;
    if (!state.runs.length) {
      table.innerHTML = "<tbody><tr><td class='muted'>暂无训练记录，先到「训练管理」跑一次快速验证。</td></tr></tbody>";
      return;
    }
    const rows = state.runs.map((r) => {
      const base = OFFLINE ? "artifacts/" + r.name + "/" : "/artifact/" + r.name + "/";
      const weight = r.files && r.files["best_model.pt"]
        ? (OFFLINE ? `<span class="muted">${mb(r.model_bytes)}（静态页不提供下载）</span>`
                   : `<a class="btn ghost" href="${base}best_model.pt" download>下载 ${mb(r.model_bytes)}</a>`)
        : '<span class="muted">缺失</span>';
      return `<tr>
        <td><b>${r.name}</b></td>
        <td>${r.model_title || r.model || "—"}</td>
        <td>${r.best_epoch || "—"}</td>
        <td>${pct(r.accuracy)}</td>
        <td>${fixed(r.macro_f1, 4)}</td>
        <td>${r.param_count ? Number(r.param_count).toLocaleString() : "—"}</td>
        <td>${weight}</td>
        <td>
          <button class="btn ghost" data-model-config="${r.name}">查看配置</button>
          <button class="btn ghost" data-use-run="${r.name}">用于推理</button>
        </td>
      </tr>`;
    }).join("");
    table.innerHTML = `<thead><tr><th>记录</th><th>架构</th><th>最佳轮</th><th>准确率</th>
      <th>Macro-F1</th><th>参数量</th><th>权重</th><th>操作</th></tr></thead><tbody>${rows}</tbody>`;
  }

  function showModelConfig(name) {
    const run = state.runs.find((r) => r.name === name);
    const box = $("#model-config");
    if (!run || !run.config) {
      box.textContent = "该记录没有 model_config.json";
      return;
    }
    box.textContent = JSON.stringify(run.config, null, 2);
  }

  // ------------------------------------------------------------ 结果评估
  function renderEvalSelectors() {
    const opts = state.runs.map((r) =>
      `<option value="${r.name}">${r.name} · ${r.model_title || r.model} · ${pct(r.accuracy)}</option>`).join("");
    const evalSel = $("#eval-run");
    const inferSel = $("#infer-run");
    const prevEval = evalSel.value;
    const prevInfer = inferSel.value;
    evalSel.innerHTML = opts || "<option>暂无训练记录</option>";
    inferSel.innerHTML = opts || "<option>暂无训练记录</option>";
    if (state.defaultRun) {
      evalSel.value = prevEval || state.defaultRun;
      inferSel.value = prevInfer || state.defaultRun;
    }
  }

  async function loadRuns() {
    try {
      let payload;
      if (OFFLINE) {
        payload = await fetch("workbench.json").then((r) => r.json()).catch(() => ({ runs: [] }));
      } else {
        payload = await api("/api/runs");
      }
      state.runs = payload.runs || [];
      state.defaultRun = payload.default_run || state.defaultRun;
      renderEvalSelectors();
      renderEval();
      renderModels();
      renderConfig();
    } catch (e) {
      console.error(e);
    }
  }

  function renderEval() {
    const name = $("#eval-run").value;
    const run = state.runs.find((r) => r.name === name) || state.runs[0];
    if (!run) {
      statCards($("#eval-stats"), [{ value: "暂无", label: "还没有训练记录，请先完成一次训练", warn: true }]);
      return;
    }
    statCards($("#eval-stats"), [
      { value: pct(run.accuracy), label: "测试准确率", sub: `测试集 ${run.test_size || "—"} 条` },
      { value: fixed(run.macro_f1, 4), label: "测试 Macro-F1", sub: `最佳轮次 ${run.best_epoch || "—"}` },
      { value: fixed(run.infer_time_sec, 3) + "s", label: "全测试集推理耗时", sub: `${run.device || ""}` },
      { value: (run.epochs_run || 0) + " 轮", label: "训练轮数", sub: `${fixed(run.train_time_sec, 1)}s` },
      { value: run.cpu_check && run.cpu_check.passed ? "通过" : (run.cpu_check && run.cpu_check.checked ? "未通过" : "未检查"),
        label: "CPU 权重一致性", sub: run.cpu_check && run.cpu_check.max_abs_diff !== undefined
          ? "最大偏差 " + run.cpu_check.max_abs_diff : "" },
    ]);

    const pc = run.per_class || {};
    const rows = Object.entries(pc).map(([label, m]) => `
      <tr><td>${label}</td><td>${fixed(m.precision, 4)}</td><td>${fixed(m.recall, 4)}</td>
      <td>${fixed(m.f1, 4)}</td><td>${m.support}</td></tr>`).join("");
    $("#per-class").innerHTML = rows
      ? `<thead><tr><th>类别</th><th>精确率</th><th>召回率</th><th>F1</th><th>样本数</th></tr></thead><tbody>${rows}</tbody>`
      : "<tbody><tr><td class='muted'>暂无数据</td></tr></tbody>";

    const base = OFFLINE ? "artifacts/" + run.name + "/" : "/artifact/" + run.name + "/";
    $("#fig-curve").src = base + "training_curves.png";
    $("#fig-cm").src = base + "confusion_matrix.png";

    const files = run.files || {};
    const map = {
      "best_model.pt": "best_model.pt", "model_config.json": "model_config.json",
      "training_history.json": "training_history.json", "training_curves.png": "training_curves.png",
      "test_metrics.json": "test_metrics.json", "confusion_matrix.png": "confusion_matrix.png",
      "cpu_verification.json": "cpu_verification.json",
    };
    $("#artifact-list").innerHTML = Object.entries(map).map(([k, v]) => {
      const ok = files[k];
      return `<li><span>${v}</span><b class="${ok ? "ok" : "miss"}">${ok ? "已生成" : "缺失"}</b></li>`;
    }).join("") + `<li><span>最近更新</span><b>${run.mtime || "—"}</b></li>`;

    $("#download-row").innerHTML =
      `<a class="btn ghost" href="${base}best_model.pt" download>下载权重</a>` +
      `<a class="btn ghost" href="${base}model_config.json" download>下载配置</a>` +
      `<a class="btn ghost" href="${base}test_metrics.json" download>下载指标</a>`;
  }

  // ------------------------------------------------------------ 推理预测
  async function doInfer() {
    const text = $("#infer-text").value.trim();
    if (!text) {
      $("#infer-hint").textContent = "请先输入一条评论";
      return;
    }
    $("#btn-infer").disabled = true;
    $("#infer-hint").textContent = "分析中…";
    try {
      const run = $("#infer-run").value;
      const res = await api("/api/predict", { method: "POST", body: JSON.stringify({ text: text, run: run }) });
      if (!res.ok) {
        $("#infer-result").innerHTML = `<p class="muted">${res.reason || "分析失败"}</p>`;
        $("#infer-hint").textContent = "";
        return;
      }
      renderInfer(res);
      $("#infer-hint").textContent = `使用模型：${res.model || run} · 训练记录 ${res.run}`;
    } catch (e) {
      $("#infer-hint").textContent = String(e);
    } finally {
      $("#btn-infer").disabled = false;
    }
  }

  function renderInfer(res) {
    const positive = res.label === "正面";
    const cls = positive ? "pos" : "neg";
    const scores = res.scores || {};
    const bars = Object.entries(scores).map(([k, v]) => `
      <div class="score-row">
        <span>${k}</span>
        <div class="score-track"><div class="score-fill ${k === "正面" ? "pos" : "neg"}" style="width:${(v * 100).toFixed(1)}%"></div></div>
        <b>${(v * 100).toFixed(2)}%</b>
      </div>`).join("");

    $("#infer-result").className = "";
    $("#infer-result").innerHTML = `
      <div class="verdict ${cls}">
        <span class="verdict-label">${res.label}</span>
        <span class="verdict-score">置信度 ${pct(res.confidence)}</span>
      </div>
      ${bars}
      <p class="muted">关注词 Top${res.top_tokens.length}：${
        res.top_tokens.map((t) => `${t.token}(${t.weight.toFixed(3)})`).join("、")}</p>`;

    const max = Math.max.apply(null, res.tokens.map((t) => t.weight).concat([1e-6]));
    const view = $("#token-view");
    if (view.className.indexOf("empty") >= 0) view.className = "token-view";
    view.innerHTML = res.tokens.map((t) => {
      const alpha = 0.12 + 0.68 * (t.weight / max);
      return `<span class="tok" style="background:rgba(31,58,95,${alpha.toFixed(3)})"
        title="权重 ${t.weight.toFixed(4)}">${t.token}</span>`;
    }).join("");
  }

  // ------------------------------------------------------------ 事件绑定
  function bind() {
    // 左侧导航与页内跳转（事件委托，兼容动态渲染的按钮）
    document.addEventListener("click", (ev) => {
      const navBtn = ev.target.closest("[data-section-button]");
      if (navBtn) { switchSection(navBtn.dataset.sectionButton, { scroll: true }); return; }
      const openBtn = ev.target.closest("[data-open-section]");
      if (openBtn) { switchSection(openBtn.dataset.openSection, { scroll: true }); return; }
      const sampleBtn = ev.target.closest("[data-sample]");
      if (sampleBtn) {
        $("#infer-text").value = SAMPLES[Number(sampleBtn.dataset.sample)] || SAMPLES[0];
        switchSection("inference", { scroll: true });
        $("#infer-hint").textContent = "已填入示例评论，点击「开始分析」查看结果。";
        return;
      }
      const cfgBtn = ev.target.closest("[data-model-config]");
      if (cfgBtn) { showModelConfig(cfgBtn.dataset.modelConfig); return; }
      const useBtn = ev.target.closest("[data-use-run]");
      if (useBtn) {
        $("#infer-run").value = useBtn.dataset.useRun;
        switchSection("inference", { scroll: true });
        $("#infer-hint").textContent = "已切换到训练记录 " + useBtn.dataset.useRun + " 的模型。";
      }
    });

    $("#btn-prepare").addEventListener("click", OFFLINE ? () => {} : doPrepare);
    $("#btn-train").addEventListener("click", OFFLINE ? () => {} : startTrain);
    $("#btn-infer").addEventListener("click", OFFLINE ? () => {} : doInfer);
    $("#eval-run").addEventListener("change", renderEval);
    $("#train-mode").addEventListener("change", () => {
      const smoke = $("#train-mode").value === "smoke";
      $("#train-epochs").value = smoke ? 1 : 8;
      $("#train-run").value = smoke ? "smoke" : "full";
    });
    $("#train-model").addEventListener("change", renderConfig);
    $$('input[name="architecture"]').forEach((radio) => {
      radio.addEventListener("change", () => {
        $("#train-model").value = radio.value;
        renderConfig();
      });
    });

    if (OFFLINE) {
      $$("#btn-prepare, #btn-train, #btn-infer").forEach((b) => { b.disabled = true; });
      $("#train-hint").textContent = "静态展示页：训练与实时推理需要在本地运行 python demo.py 后使用。";
      $("#infer-hint").textContent = "静态展示页不提供在线推理，请在本地运行 demo.py。";
      $("#prepare-status").textContent = "静态展示页：数据准备需要在本地运行 python demo.py 后使用。";
    }
  }

  document.addEventListener("DOMContentLoaded", async () => {
    renderSamples();
    bind();
    initSections();
    await loadState();
    renderEval();
  });
})();
