"use strict";

/**
 * 浏览器内训练：在本页面用 TensorFlow.js 训练一个小型 TextCNN。
 *
 * 数据来自 data/（build_browser_dataset.py 导出的小样本），
 * 训练、验证、测试、导出全部在本机浏览器完成，不请求后台接口、不上传数据。
 * 因为没有 Python 端 jieba，这里用「词典最大匹配」切词近似 jieba 的结果。
 */
const BrowserTrainer = (() => {
  const DATA_DIR = "data/";
  const CLASS_NAMES = ["负面", "正面"];
  const MAX_MATCH_LEN = 6;
  const HISTORY_LIMIT = 30;

  const state = {
    meta: null,
    vocab: null,
    index: null,
    wordSet: null,
    tensors: null,
    model: null,
    history: [],
    training: false,
    cancel: false,
    bestWeights: null,
    lastTest: null,
    ready: false,
  };

  const $ = (sel) => document.querySelector(sel);
  const on = (el, ev, fn) => el && el.addEventListener(ev, fn);

  function setText(sel, text) {
    const el = $(sel);
    if (el) el.textContent = text;
  }

  function log(line) {
    const box = $("#bt-log");
    if (!box) return;
    box.textContent += (box.textContent ? "\n" : "") + line;
    box.scrollTop = box.scrollHeight;
  }

  async function fetchJson(path) {
    const res = await fetch(path, { cache: "no-store" });
    if (!res.ok) throw new Error(`${path} 加载失败（HTTP ${res.status}）`);
    return res.json();
  }

  async function fetchUint16(path) {
    const res = await fetch(path, { cache: "no-store" });
    if (!res.ok) throw new Error(`${path} 加载失败（HTTP ${res.status}）`);
    return new Uint16Array(await res.arrayBuffer());
  }

  async function fetchUint8(path) {
    const res = await fetch(path, { cache: "no-store" });
    if (!res.ok) throw new Error(`${path} 加载失败（HTTP ${res.status}）`);
    return new Uint8Array(await res.arrayBuffer());
  }

  function toTensor2d(ids, rows, cols) {
    const flat = new Float32Array(rows * cols);
    for (let i = 0; i < flat.length; i++) flat[i] = ids[i];
    return tf.tensor2d(flat, [rows, cols], "float32");
  }

  async function loadDataset() {
    const meta = await fetchJson(DATA_DIR + "meta.json");
    const vocab = await fetchJson(DATA_DIR + "vocab.json");
    const index = new Map();
    vocab.forEach((w, i) => index.set(w, i));
    state.meta = meta;
    state.vocab = vocab;
    state.index = index;
    state.wordSet = new Set(vocab.slice(2));

    const seqLen = meta.seq_len;
    const sets = {};
    for (const split of ["train", "val", "test"]) {
      const n = meta.counts[split];
      const tx = await fetchUint16(`${DATA_DIR}${split}_X.bin`);
      const ty = await fetchUint8(`${DATA_DIR}${split}_y.bin`);
      sets[split] = {
        n,
        x: toTensor2d(tx, n, seqLen),
        y: tf.tensor1d(Array.from(ty), "float32"),
        rawX: tx,
        rawY: ty,
      };
    }
    state.tensors = sets;
    state.ready = true;
    return meta;
  }

  /** 词典最大匹配切词：优先匹配词表里的长词，找不到就退回单字。 */
  function tokenize(text) {
    const out = [];
    let i = 0;
    while (i < text.length) {
      const ch = text[i];
      if (/\s/.test(ch)) { i += 1; continue; }
      let matched = null;
      const limit = Math.min(MAX_MATCH_LEN, text.length - i);
      for (let len = limit; len >= 2; len--) {
        const word = text.substr(i, len);
        if (state.wordSet.has(word)) { matched = word; break; }
      }
      if (matched) { out.push(matched); i += matched.length; }
      else { out.push(ch); i += 1; }
    }
    return out;
  }

  function encode(text) {
    const seqLen = state.meta.seq_len;
    const tokens = tokenize(text);
    const ids = tokens.slice(0, seqLen).map((w) => {
      const id = state.index.get(w);
      return id === undefined ? state.meta.unk_index : id;
    });
    const padded = ids.concat(new Array(Math.max(0, seqLen - ids.length)).fill(state.meta.pad_index));
    return { tokens: tokens.slice(0, seqLen), ids: padded };
  }

  function buildModel(cfg) {
    const vocabSize = state.meta.vocab_size;
    const seqLen = state.meta.seq_len;
    const embedDim = cfg.embedDim || 64;
    const filters = cfg.filters || 128;

    const input = tf.input({ shape: [seqLen] });
    const emb = tf.layers.embedding({
      inputDim: vocabSize,
      outputDim: embedDim,
      inputLength: seqLen,
    }).apply(input);

    const branches = [3, 4, 5].map((k) => {
      const conv = tf.layers.conv1d({
        filters,
        kernelSize: k,
        padding: "same",
        strides: 1,
        activation: "relu",
      }).apply(emb);
      return tf.layers.globalMaxPool1d({}).apply(conv);
    });

    const merged = tf.layers.concatenate({}).apply(branches);
    const dropped = tf.layers.dropout({ rate: 0.3 }).apply(merged);
    const output = tf.layers.dense({ units: 2, activation: "softmax" }).apply(dropped);

    const model = tf.model({ inputs: input, outputs: output });
    model.compile({
      optimizer: tf.train.adam(cfg.lr || 0.001),
      loss: "sparseCategoricalCrossentropy",
      metrics: ["accuracy"],
    });
    return model;
  }

  function macroF1(yTrue, yPred) {
    const cm = [[0, 0], [0, 0]];
    for (let i = 0; i < yTrue.length; i++) cm[yTrue[i]][yPred[i]] += 1;
    let f1Sum = 0;
    for (let c = 0; c < 2; c++) {
      const tp = cm[c][c];
      const fp = cm[1 - c][c];
      const fn = cm[c][1 - c];
      const precision = tp + fp === 0 ? 0 : tp / (tp + fp);
      const recall = tp + fn === 0 ? 0 : tp / (tp + fn);
      f1Sum += precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
    }
    return { f1: f1Sum / 2, cm };
  }

  async function predictSet(model, set) {
    const probs = model.predict(set.x);
    const pred = Array.from(await probs.argMax(-1).data());
    probs.dispose();
    const yTrue = Array.from(set.rawY);
    let correct = 0;
    for (let i = 0; i < yTrue.length; i++) if (pred[i] === yTrue[i]) correct += 1;
    const { f1, cm } = macroF1(yTrue, pred);
    return {
      accuracy: correct / yTrue.length,
      f1,
      macroF1: f1,
      confusion: cm,
      pred,
      yTrue,
    };
  }

  function drawCurves() {
    const hist = state.history;
    const panels = [
      { id: "#bt-curve-loss", key: "loss", label: "损失" },
      { id: "#bt-curve-acc", key: "acc", label: "准确率" },
    ];
    panels.forEach(({ id, key, label }) => {
      const canvas = $(id);
      if (!canvas) return;
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth || 320;
      const h = canvas.clientHeight || 160;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const pad = { l: 34, r: 10, t: 12, b: 20 };
      const plotW = w - pad.l - pad.r;
      const plotH = h - pad.t - pad.b;
      ctx.strokeStyle = "rgba(15,23,42,0.15)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.l, pad.t);
      ctx.lineTo(pad.l, pad.t + plotH);
      ctx.lineTo(pad.l + plotW, pad.t + plotH);
      ctx.stroke();

      if (!hist.length) {
        ctx.fillStyle = "rgba(15,23,42,0.45)";
        ctx.font = "12px sans-serif";
        ctx.fillText("训练后显示" + label + "曲线", pad.l + 8, pad.t + 18);
        return;
      }

      const series = [
        { values: hist.map((h2) => h2[key]), color: "#2563eb" },
        { values: hist.map((h2) => h2["val_" + key]), color: "#f97316", dash: [4, 3] },
      ];
      const flat = series.flatMap((s) => s.values);
      let min = Math.min(...flat);
      let max = Math.max(...flat);
      if (max - min < 1e-6) { max += 0.001; min -= 0.001; }
      const padY = (max - min) * 0.08;
      min -= padY; max += padY;

      const px = (i) => pad.l + (hist.length === 1 ? plotW / 2 : (i / (hist.length - 1)) * plotW);
      const py = (v) => pad.t + plotH - ((v - min) / (max - min)) * plotH;

      series.forEach((s) => {
        ctx.beginPath();
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 2;
        if (s.dash) ctx.setLineDash(s.dash); else ctx.setLineDash([]);
        s.values.forEach((v, i) => (i === 0 ? ctx.moveTo(px(i), py(v)) : ctx.lineTo(px(i), py(v))));
        ctx.stroke();
        ctx.setLineDash([]);
        s.values.forEach((v, i) => {
          ctx.beginPath();
          ctx.fillStyle = s.color;
          ctx.arc(px(i), py(v), 2.5, 0, Math.PI * 2);
          ctx.fill();
        });
      });

      ctx.fillStyle = "rgba(15,23,42,0.6)";
      ctx.font = "11px sans-serif";
      ctx.fillText(max.toFixed(3), 2, pad.t + 8);
      ctx.fillText(min.toFixed(3), 2, pad.t + plotH);
      ctx.fillText("轮次", pad.l + plotW - 26, pad.t + plotH + 15);
    });
  }

  function renderEpoch(epoch, total, tr, va) {
    const bar = $("#bt-bar");
    if (bar) bar.style.width = `${Math.round((epoch / total) * 100)}%`;
    const row = $("#bt-metrics");
    if (row) {
      row.innerHTML = [
        ["已训轮次", `${epoch} / ${total}`],
        ["训练损失", tr.loss.toFixed(4)],
        ["验证准确率", `${(va.acc * 100).toFixed(2)}%`],
        ["验证 Macro-F1", va.f1.toFixed(4)],
      ].map(([label, value]) => `<div class="stat"><div class="stat-value">${value}</div>`
        + `<div class="stat-label">${label}</div></div>`).join("");
    }
    log(`Epoch ${epoch}/${total}  loss=${tr.loss.toFixed(4)}  acc=${(tr.acc * 100).toFixed(2)}%  `
      + `val_loss=${va.loss.toFixed(4)}  val_acc=${(va.acc * 100).toFixed(2)}%  val_macro_f1=${va.f1.toFixed(4)}`);
  }

  async function train(cfg) {
    if (state.training) return;
    state.training = true;
    state.cancel = false;
    state.history = [];
    state.lastTest = null;
    const startBtn = $("#btn-bt-start");
    const stopBtn = $("#btn-bt-stop");
    if (startBtn) startBtn.disabled = true;
    if (stopBtn) stopBtn.disabled = false;
    setText("#bt-log", "");
    setText("#bt-result", "训练中…");
    document.querySelector("#bt-result")?.classList.add("empty");
    setText("#bt-status", "正在训练");

    const t0 = performance.now();
    try {
      if (!state.ready) await init();
      if (typeof tf === "undefined") throw new Error("TensorFlow.js 没有加载成功，无法在浏览器内训练");
      if (state.model) { state.model.dispose(); state.model = null; }
      if (state.bestWeights) { state.bestWeights.forEach((w) => w.dispose()); state.bestWeights = null; }

      state.model = buildModel(cfg);
      const params = state.model.countParams();
      log(`模型：TextCNN(embedding 64, 卷积 3/4/5 × ${cfg.filters || 128})  参数 ${params.toLocaleString()}`);
      log(`样本：train ${state.meta.counts.train} / val ${state.meta.counts.val} / test ${state.meta.counts.test}`
        + `  序列长度 ${state.meta.seq_len}  词表 ${state.meta.vocab_size}`);
      log(`后端：${tf.getBackend()}  轮数 ${cfg.epochs}  批大小 ${cfg.batch}  学习率 ${cfg.lr}`);

      const trainSet = state.tensors.train;
      const valSet = state.tensors.val;
      let bestF1 = -1;

      for (let epoch = 1; epoch <= cfg.epochs; epoch++) {
        if (state.cancel) { log("已收到停止指令，保留当前最优权重。"); break; }
        const t1 = performance.now();
        const h = await state.model.fit(trainSet.x, trainSet.y, {
          epochs: 1,
          batchSize: cfg.batch,
          shuffle: true,
          validationData: [valSet.x, valSet.y],
          verbose: 0,
        });
        const loss = h.history.loss[0];
        const acc = h.history.acc ? h.history.acc[0] : h.history.accuracy[0];
        const valLoss = h.history.val_loss[0];
        const valAcc = h.history.val_acc ? h.history.val_acc[0] : h.history.val_accuracy[0];

        const va = await predictSet(state.model, valSet);
        state.history.push({ epoch, loss, acc, val_loss: valLoss, val_acc: valAcc, val_f1: va.f1 });
        renderEpoch(epoch, cfg.epochs, { loss, acc }, { loss: valLoss, acc: valAcc, f1: va.f1 });
        log(`  └ 用时 ${((performance.now() - t1) / 1000).toFixed(2)}s，本轮验证集 Macro-F1 ${va.f1.toFixed(4)}`);
        drawCurves();
        await tf.nextFrame();

        if (va.f1 > bestF1) {
          bestF1 = va.f1;
          if (state.bestWeights) state.bestWeights.forEach((w) => w.dispose());
          state.bestWeights = state.model.getWeights().map((w) => w.clone());
          log(`  └ 新的验证集最优（Macro-F1 ${bestF1.toFixed(4)}），已记录权重`);
        }
      }

      // 回填最优权重后做一次独立测试集评估
      if (state.bestWeights) state.model.setWeights(state.bestWeights);
      const test = await predictSet(state.model, state.tensors.test);
      state.lastTest = test;
      const seconds = (performance.now() - t0) / 1000;
      log(`训练结束：${seconds.toFixed(1)}s。独立测试集 accuracy=${(test.accuracy * 100).toFixed(2)}% `
        + `macro_f1=${test.macroF1.toFixed(4)}`);

      const el = $("#bt-val");
      if (el) {
        el.innerHTML = [
          ["测试准确率", `${(test.accuracy * 100).toFixed(2)}%`],
          ["测试 Macro-F1", test.macroF1.toFixed(4)],
          ["最优验证 Macro-F1", bestF1.toFixed(4)],
          ["训练耗时", `${seconds.toFixed(1)}s`],
        ].map(([label, value]) => `<div class="stat"><div class="stat-value">${value}</div>`
          + `<div class="stat-label">${label}</div></div>`).join("");
      }
      setText("#bt-status", `训练完成 · 测试 Macro-F1 ${test.macroF1.toFixed(4)}`);
      setText("#bt-result", "模型已就绪，可以在下面输入评论试预测。");
      document.querySelector("#bt-result")?.classList.remove("empty");
    } catch (err) {
      console.error(err);
      log("训练失败：" + err.message);
      setText("#bt-status", "训练失败");
      setText("#bt-result", "训练失败：" + err.message);
    } finally {
      state.training = false;
      if (startBtn) startBtn.disabled = false;
      if (stopBtn) stopBtn.disabled = true;
    }
  }

  function renderTokenView(tokens, probs) {
    const box = $("#bt-token");
    if (!box) return;
    box.innerHTML = "";
    box.classList.toggle("empty", tokens.length === 0);
    if (!tokens.length) { box.textContent = "分析后在这里显示每个词被关注的强度"; return; }
    tokens.forEach((tok, i) => {
      const span = document.createElement("span");
      span.className = "tok";
      const w = probs[i] === undefined ? 0 : probs[i];
      span.textContent = tok;
      span.title = `关注强度 ${(w * 100).toFixed(0)}%`;
      // 浏览器版没有注意力矩阵，用「逐词遮挡后正面概率下降量」近似关注强度
      span.style.background = `rgba(44, 84, 128, ${(0.22 + w * 0.78).toFixed(3)})`;
      box.appendChild(span);
    });
  }

  async function occlusionWeights(text) {
    if (!state.model) return [];
    const { tokens, ids } = encode(text);
    if (!tokens.length) return [];
    const seqLen = state.meta.seq_len;
    const rows = tokens.length + 1;
    const base = new Float32Array(rows * seqLen);
    base.set(ids, 0);
    for (let i = 0; i < tokens.length; i++) {
      const copy = ids.slice();
      copy[i] = state.meta.pad_index;
      base.set(copy, (i + 1) * seqLen);
    }
    const t = tf.tensor2d(base, [rows, seqLen]);
    const probs = state.model.predict(t);
    const flat = await probs.data();
    probs.dispose();
    t.dispose();
    const basePos = flat[1];
    const weights = [];
    for (let i = 0; i < tokens.length; i++) {
      const pos = flat[(i + 1) * 2 + 1];
      weights.push(Math.max(0, Math.min(1, basePos - pos + 0.0)));
    }
    const max = Math.max(...weights, 1e-6);
    return weights.map((w) => w / max);
  }

  async function predict(text) {
    if (!state.model) throw new Error("还没有训练好的浏览器模型");
    if (!text.trim()) throw new Error("请输入一条评论");
    const { tokens, ids } = encode(text);
    const t = tf.tensor2d(new Float32Array(ids), [1, state.meta.seq_len]);
    const probs = state.model.predict(t);
    const p = Array.from(await probs.data());
    probs.dispose();
    t.dispose();
    const idx = p[1] >= p[0] ? 1 : 0;
    const weights = await occlusionWeights(text);
    return { label: CLASS_NAMES[idx], polarity: idx, confidence: p[idx], probs: p, tokens, weights };
  }

  async function download() {
    if (!state.model) throw new Error("还没有可导出的模型");
    try {
      await state.model.save("downloads://nlp2-textcnn-browser");
      log("已导出 model.json 与 weights.bin（浏览器下载目录）");
    } catch (err) {
      await state.model.save("indexeddb://nlp2-textcnn-browser");
      log("下载导出不可用（" + err.message + "），已保存到浏览器 IndexedDB：" + "indexeddb://nlp2-textcnn-browser");
    }
  }

  async function loadSaved() {
    try {
      const model = await tf.loadLayersModel("indexeddb://nlp2-textcnn-browser");
      if (state.model) state.model.dispose();
      state.model = model;
      model.compile({
        optimizer: tf.train.adam(0.001),
        loss: "sparseCategoricalCrossentropy",
        metrics: ["accuracy"],
      });
      setText("#bt-status", "已从 IndexedDB 恢复上次训练的模型");
      log("已恢复 IndexedDB 中的模型，可直接推理（继续训练会重新初始化权重）。");
      return true;
    } catch (err) {
      log("没有找到可恢复的模型：" + err.message);
      return false;
    }
  }

  async function loadTensorflow() {
    if (typeof tf !== "undefined") return true;
    await new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "vendor/tf.min.js";
      s.onload = () => resolve();
      s.onerror = () => reject(new Error("vendor/tf.min.js 加载失败"));
      document.head.appendChild(s);
    });
    return typeof tf !== "undefined";
  }

  async function init() {
    const pill = $("#bt-backend");
    try {
      if (pill) pill.textContent = "正在加载 TensorFlow.js…";
      await loadTensorflow();
      if (pill) pill.textContent = "后端：" + tf.getBackend();
      const meta = await loadDataset();
      setText("#bt-dataset",
        `小样本数据集：train ${meta.counts.train} / val ${meta.counts.val} / test ${meta.counts.test}，`
        + `序列长度 ${meta.seq_len}，词表 ${meta.vocab_size}`);
      log("数据集已加载：" + JSON.stringify(meta.counts));
      log("后端：" + tf.getBackend() + "（WebGL 不可用时自动退到 CPU，训练会明显变慢）");
      drawCurves();
      return true;
    } catch (err) {
      setText("#bt-dataset", "数据集加载失败：" + err.message);
      log("数据集加载失败：" + err.message);
      log("如果直接双击打开 html，浏览器会拦截本地文件的 fetch；请用 python demo.py 启动本地服务，或访问 GitHub Pages 站点。");
      return false;
    }
  }

  function bind() {
    const section = $('[data-section="browser"]');
    if (section) {
      on($("#btn-bt-start"), "click", () => {
        const cfg = {
          epochs: Number($("#bt-epochs")?.value || 3),
          batch: Number($("#bt-batch")?.value || 64),
          lr: Number($("#bt-lr")?.value || 0.001),
          filters: Number($("#bt-filters")?.value || 128),
        };
        train(cfg);
      });
      on($("#btn-bt-stop"), "click", () => { state.cancel = true; log("收到停止请求，本轮结束后停下。"); });
      on($("#btn-bt-download"), "click", () => download().catch((e) => log("导出失败：" + e.message)));
      on($("#btn-bt-load"), "click", () => loadSaved());
      on($("#btn-bt-predict"), "click", async () => {
        const box = $("#bt-result");
        try {
          const r = await predict($("#bt-text")?.value || "");
          if (box) {
            box.classList.remove("empty");
            const cls = r.polarity === 1 ? "pos" : "neg";
            box.innerHTML = `<div class="verdict ${cls}"><span class="verdict-label">${r.label}</span>`
              + `<span class="verdict-score">正面 ${(r.probs[1] * 100).toFixed(2)}% · `
              + `负面 ${(r.probs[0] * 100).toFixed(2)}%</span></div>`;
          }
          renderTokenView(r.tokens, r.weights);
        } catch (err) {
          log("预测失败：" + err.message);
        }
      });
      document.querySelectorAll("[data-bt-sample]").forEach((btn) => {
        on(btn, "click", () => {
          const ta = $("#bt-text");
          if (ta) ta.value = btn.getAttribute("data-bt-sample");
        });
      });
    }
    // 首次进入「浏览器训练」时才加载数据，避免拖慢首屏
    on(document, "click", (ev) => {
      const btn = ev.target.closest('[data-section-button="browser"]');
      if (btn && !state.ready && !state.training) init();
    });
    if (location.hash === "#browser") setTimeout(init, 300);
    window.addEventListener("resize", () => drawCurves());
  }

  document.addEventListener("DOMContentLoaded", bind);

  return {
    init,
    train,
    predict,
    loadDataset,
    tokenize,
    renderHistory(history) {
      state.history = Array.isArray(history) ? history : [];
      drawCurves();
    },
    get state() { return state; },
  };
})();

window.BrowserTrainer = BrowserTrainer;
