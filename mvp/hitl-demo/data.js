/* =========================================================================
   类器官标注平台 · HITL MVP —— 数据与指标层
   纯前端、无依赖。样本图像由程序化合成（确定性种子），指标为真实几何计算。
   ========================================================================= */
(function (global) {
  'use strict';

  /* ---------------- 随机数 ---------------- */
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* ---------------- 标签体系（与 utils/taxonomy.py 的 4 分类一致） ---------------- */
  const TAXONOMY = [
    { id: 'CYSTIC',  name: '囊性类器官', short: '囊性', color: '#4cc9f0', rgb: [76, 201, 240] },
    { id: 'SOLID',   name: '实性类器官', short: '实性', color: '#f472b6', rgb: [244, 114, 182] },
    { id: 'BUDDING', name: '出芽类器官', short: '出芽', color: '#ffb703', rgb: [255, 183, 3] },
    { id: 'DEBRIS',  name: '碎片/伪影', short: '碎片', color: '#94a3b8', rgb: [148, 163, 184] }
  ];
  const CLS = {}; TAXONOMY.forEach(c => CLS[c.id] = c);

  /* ---------------- 几何 ---------------- */
  function blob(cx, cy, R, rnd, squash) {
    const n = 26, pts = [];
    const a1 = 0.09 + rnd() * 0.10, a2 = 0.04 + rnd() * 0.07;
    const p1 = rnd() * 6.283, p2 = rnd() * 6.283;
    const sq = squash == null ? 0.90 + rnd() * 0.12 : squash;
    for (let i = 0; i < n; i++) {
      const t = (i / n) * Math.PI * 2;
      const r = R * (1 + a1 * Math.sin(3 * t + p1) + a2 * Math.sin(5 * t + p2));
      pts.push([cx + Math.cos(t) * r, cy + Math.sin(t) * r * sq]);
    }
    return pts;
  }
  function centroid(pts) {
    let x = 0, y = 0;
    for (const p of pts) { x += p[0]; y += p[1]; }
    return [x / pts.length, y / pts.length];
  }
  function area(pts) {
    let s = 0;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      s += a[0] * b[1] - b[0] * a[1];
    }
    return Math.abs(s) / 2;
  }
  function scaleAbout(pts, k, cx, cy) {
    return pts.map(p => [cx + (p[0] - cx) * k, cy + (p[1] - cy) * k]);
  }
  function shift(pts, dx, dy) {
    return pts.map(p => [p[0] + dx, p[1] + dy]);
  }
  function jitter(pts, rnd, amp) {
    const [cx, cy] = centroid(pts);
    return pts.map(p => {
      const dx = (rnd() - 0.5) * amp, dy = (rnd() - 0.5) * amp;
      const d = Math.hypot(p[0] - cx, p[1] - cy) || 1;
      const wr = 1 + ((rnd() - 0.5) * amp) / d; // 沿径向的轻微形变
      return [cx + (p[0] - cx) * wr + dx, cy + (p[1] - cy) * wr + dy];
    });
  }
  function convexHull(a, b) {
    const pts = a.concat(b).slice().sort((p, q) => p[0] - q[0] || p[1] - q[1]);
    const cross = (o, p, q) => (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0]);
    const lower = [], upper = [];
    for (const p of pts) {
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
      lower.push(p);
    }
    for (let i = pts.length - 1; i >= 0; i--) {
      const p = pts[i];
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
      upper.push(p);
    }
    lower.pop(); upper.pop();
    const hull = lower.concat(upper);
    return hull.length >= 3 ? hull : a;
  }

  /* ---------------- 样本合成 ---------------- */
  const STRATA = {
    easy:         { label: '容易',   weight: 1.0, color: '#37d39b' },
    borderline:   { label: '模糊边界', weight: 2.0, color: '#ffb703' },
    low_contrast: { label: '低对比',  weight: 2.0, color: '#a78bfa' },
    clustered:    { label: '粘连团簇', weight: 2.0, color: '#ff5d73' }
  };

  function buildSamples() {
    const spec = [
      { id: 'S-001', stratum: 'easy',         n: 5, R: 0.085, cls: ['CYSTIC', 'SOLID', 'CYSTIC', 'BUDDING', 'CYSTIC'] },
      { id: 'S-002', stratum: 'borderline',   n: 6, R: 0.075, cls: ['CYSTIC', 'CYSTIC', 'SOLID', 'BUDDING', 'CYSTIC', 'DEBRIS'] },
      { id: 'S-003', stratum: 'low_contrast', n: 4, R: 0.100, cls: ['SOLID', 'CYSTIC', 'CYSTIC', 'BUDDING'] },
      { id: 'S-004', stratum: 'clustered',    n: 7, R: 0.070, cls: ['CYSTIC', 'CYSTIC', 'CYSTIC', 'SOLID', 'BUDDING', 'CYSTIC', 'DEBRIS'] },
      { id: 'S-005', stratum: 'easy',         n: 4, R: 0.095, cls: ['BUDDING', 'CYSTIC', 'SOLID', 'CYSTIC'] }
    ];
    return spec.map((s, si) => {
      const rnd = mulberry32(1000 + si * 77);
      const polys = [];
      const positions = [];
      // 手工布点，保证不重叠过多（clustered 例外）
      const anchors = [
        [[0.28, 0.30], [0.68, 0.26], [0.30, 0.68], [0.72, 0.66], [0.50, 0.48], [0.15, 0.52], [0.85, 0.45]],
        [[0.26, 0.28], [0.70, 0.24], [0.28, 0.70], [0.72, 0.70], [0.50, 0.46], [0.86, 0.50], [0.14, 0.50]],
        [[0.30, 0.32], [0.70, 0.34], [0.34, 0.70], [0.66, 0.68], [0.50, 0.50], [0.16, 0.60], [0.84, 0.34]],
        [[0.30, 0.36], [0.42, 0.40], [0.62, 0.30], [0.66, 0.58], [0.30, 0.66], [0.52, 0.72], [0.80, 0.70]],
        [[0.28, 0.34], [0.70, 0.30], [0.32, 0.68], [0.70, 0.66], [0.50, 0.50], [0.16, 0.52], [0.84, 0.44]]
      ][si];
      for (let i = 0; i < s.n; i++) {
        const [ax, ay] = anchors[i % anchors.length];
        const jx = (rnd() - 0.5) * 0.03, jy = (rnd() - 0.5) * 0.03;
        const R = s.R * (0.78 + rnd() * 0.5);
        polys.push({ cls: s.cls[i], pts: blob(ax + jx, ay + jy, R, rnd) });
      }
      // 让 S-002 出现一对轻度粘连、S-004 出现重度粘连团簇
      if (s.stratum === 'borderline') {
        const c = centroid(polys[0].pts);
        polys[1].pts = blob(c[0] + s.R * 1.35, c[1] + s.R * 0.20, s.R * 0.95, mulberry32(7));
      }
      if (s.stratum === 'clustered') {
        const c = centroid(polys[0].pts);
        polys[1].pts = blob(c[0] + s.R * 1.25, c[1] + s.R * 0.30, s.R * 1.05, mulberry32(11));
        polys[2].pts = blob(c[0] + s.R * 0.70, c[1] - s.R * 0.95, s.R * 0.90, mulberry32(13));
      }
      return {
        id: s.id,
        stratum: s.stratum,
        imageSeed: 5000 + si * 31,
        polys: polys.map((p, i) => ({ id: s.id + '-T' + (i + 1), cls: p.cls, pts: p.pts }))
      };
    });
  }

  /* ---------------- 荧光图像渲染 ---------------- */
  function renderFluoro(cv, sample, opt) {
    opt = opt || {};
    const W = cv.width, H = cv.height;
    const g = cv.getContext('2d');
    const dim = sample.stratum === 'low_contrast' ? 0.52 : 1.0;

    const bg = g.createRadialGradient(W * 0.5, H * 0.46, W * 0.05, W * 0.5, H * 0.5, W * 0.78);
    bg.addColorStop(0, '#08161c');
    bg.addColorStop(0.55, '#050d12');
    bg.addColorStop(1, '#02060a');
    g.fillStyle = bg; g.fillRect(0, 0, W, H);

    // 本底纹理
    const rnd = mulberry32(sample.imageSeed);
    for (let i = 0; i < 1400; i++) {
      const x = rnd() * W, y = rnd() * H, r = rnd() * 1.6 + 0.3;
      g.fillStyle = 'rgba(120,180,210,' + (0.012 + rnd() * 0.05).toFixed(3) + ')';
      g.beginPath(); g.arc(x, y, r, 0, 6.283); g.fill();
    }

    // 实例
    for (const inst of sample.polys) {
      const pts = inst.pts.map(p => [p[0] * W, p[1] * H]);
      const c = centroid(pts);
      let R = 0;
      for (const p of pts) R = Math.max(R, Math.hypot(p[0] - c[0], p[1] - c[1]));

      g.save();
      g.beginPath();
      pts.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]));
      g.closePath();

      const grd = g.createRadialGradient(c[0], c[1], R * 0.10, c[0], c[1], R * 1.02);
      grd.addColorStop(0, 'rgba(70,150,190,' + (0.16 * dim).toFixed(3) + ')');
      grd.addColorStop(0.62, 'rgba(60,150,200,' + (0.30 * dim).toFixed(3) + ')');
      grd.addColorStop(0.93, 'rgba(150,235,255,' + (0.62 * dim).toFixed(3) + ')');
      grd.addColorStop(1, 'rgba(190,250,255,' + (0.80 * dim).toFixed(3) + ')');
      g.fillStyle = grd;
      g.shadowColor = 'rgba(90,210,255,' + (0.55 * dim).toFixed(3) + ')';
      g.shadowBlur = W * 0.020;
      g.fill();
      g.shadowBlur = 0;

      g.lineWidth = Math.max(1.2, W * 0.0032);
      g.strokeStyle = 'rgba(200,250,255,' + (0.85 * dim).toFixed(3) + ')';
      g.stroke();

      // 内部结构（类器官腔隙感）
      g.globalAlpha = 0.30 * dim;
      const iv = 3 + Math.floor(mulberry32(inst.id.length * 97 + Math.round(c[0]))() * 3);
      for (let k = 0; k < iv; k++) {
        const a = (k / iv) * 6.283 + 0.6;
        const rr = R * (0.18 + 0.34 * ((k * 37) % 10) / 10);
        g.fillStyle = 'rgba(10,40,60,.65)';
        g.beginPath();
        g.arc(c[0] + Math.cos(a) * rr, c[1] + Math.sin(a) * rr * 0.9, R * 0.14, 0, 6.283);
        g.fill();
      }
      g.globalAlpha = 1;
      g.restore();
    }

    // 暗角
    const vg = g.createRadialGradient(W * 0.5, H * 0.5, W * 0.30, W * 0.5, H * 0.5, W * 0.76);
    vg.addColorStop(0, 'rgba(0,0,0,0)');
    vg.addColorStop(1, 'rgba(0,0,0,.55)');
    g.fillStyle = vg; g.fillRect(0, 0, W, H);

    if (opt.hideWatermark !== true) {
      g.fillStyle = 'rgba(180,220,240,.42)';
      g.font = '11px "Cascadia Mono",monospace';
      g.fillText(sample.id + '  ·  ' + (sample.stratum), 10, H - 9);
    }
  }

  /* ---------------- 叠加层：轮廓 ---------------- */
  function drawInstances(cv, instances, opt) {
    opt = opt || {};
    const W = cv.width, H = cv.height;
    const g = cv.getContext('2d');
    const lw = opt.lw || Math.max(1.4, W * 0.0045);
    for (const inst of instances) {
      const c = CLS[inst.cls] || CLS.CYSTIC;
      const pts = inst.pts.map(p => [p[0] * W, p[1] * H]);
      g.beginPath();
      pts.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]));
      g.closePath();
      if (opt.fill !== false) {
        g.fillStyle = 'rgba(' + c.rgb.join(',') + ',' + (opt.fillAlpha == null ? 0.13 : opt.fillAlpha) + ')';
        g.fill();
      }
      g.lineWidth = lw;
      g.strokeStyle = c.color;
      if (opt.glow) { g.shadowColor = c.color; g.shadowBlur = 8; }
      g.stroke();
      g.shadowBlur = 0;
      if (opt.labels !== false) {
        const [cx, cy] = centroid(pts);
        g.fillStyle = 'rgba(4,10,16,.78)';
        const t = c.short;
        g.font = '600 ' + Math.round(W * 0.026) + 'px "Segoe UI","Microsoft YaHei",sans-serif';
        const tw = g.measureText(t).width + 8;
        g.fillRect(cx - tw / 2, cy - 9, tw, 17);
        g.fillStyle = c.color;
        g.fillText(t, cx - tw / 2 + 4, cy + 3);
      }
    }
  }

  /* ---------------- 掩膜与匹配 ---------------- */
  const MASK_N = 200;
  function polyMask(pts, N) {
    const cv = document.createElement('canvas');
    cv.width = cv.height = N;
    const g = cv.getContext('2d');
    g.fillStyle = '#fff';
    g.beginPath();
    pts.forEach((p, i) => i ? g.lineTo(p[0] * N, p[1] * N) : g.moveTo(p[0] * N, p[1] * N));
    g.closePath(); g.fill();
    const d = g.getImageData(0, 0, N, N).data;
    const m = new Uint8Array(N * N);
    for (let i = 0; i < N * N; i++) m[i] = d[i * 4 + 3] > 127 ? 1 : 0;
    return m;
  }
  function maskIoU(a, b) {
    let inter = 0, uni = 0;
    for (let i = 0; i < a.length; i++) {
      const x = a[i], y = b[i];
      if (x && y) inter++;
      if (x || y) uni++;
    }
    return uni ? inter / uni : 0;
  }
  function diceOf(a, b) {
    let inter = 0, sa = 0, sb = 0;
    for (let i = 0; i < a.length; i++) {
      if (a[i]) { sa++; if (b[i]) inter++; }
      if (b[i]) sb++;
    }
    return (sa + sb) ? (2 * inter) / (sa + sb) : 0;
  }

  function annotateMasks(instances) {
    return instances.map(i => ({ inst: i, mask: polyMask(i.pts, MASK_N) }));
  }

  /** 贪心匹配：按 IoU 降序连接，阈值默认 0.5 */
  function matchSets(A, B, thr) {
    thr = thr == null ? 0.5 : thr;
    const pairs = [];
    for (let i = 0; i < A.length; i++) {
      for (let j = 0; j < B.length; j++) {
        const iou = maskIoU(A[i].mask, B[j].mask);
        if (iou >= thr) pairs.push({ i, j, iou, dice: diceOf(A[i].mask, B[j].mask) });
      }
    }
    pairs.sort((p, q) => q.iou - p.iou);
    const usedA = new Set(), usedB = new Set(), out = [];
    for (const p of pairs) {
      if (usedA.has(p.i) || usedB.has(p.j)) continue;
      usedA.add(p.i); usedB.add(p.j);
      out.push(p);
    }
    return { pairs: out, unmatchedA: A.length - usedA.size, unmatchedB: B.length - usedB.size };
  }

  function boundaryPts(pts, n) {
    n = n || 56;
    const segs = [];
    let total = 0;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
      segs.push({ a, b, L }); total += L;
    }
    const step = total / n, out = [];
    let si = 0, acc = 0;
    for (let k = 0; k < n; k++) {
      const target = k * step;
      while (si < segs.length - 1 && acc + segs[si].L < target) { acc += segs[si].L; si++; }
      const t = segs[si].L ? (target - acc) / segs[si].L : 0;
      out.push([segs[si].a[0] + (segs[si].b[0] - segs[si].a[0]) * t,
                segs[si].a[1] + (segs[si].b[1] - segs[si].a[1]) * t]);
    }
    return out;
  }
  function hd95(a, b) {
    const A = boundaryPts(a), B = boundaryPts(b);
    const d1 = A.map(p => Math.min.apply(null, B.map(q => Math.hypot(p[0] - q[0], p[1] - q[1]))));
    const d2 = B.map(p => Math.min.apply(null, A.map(q => Math.hypot(p[0] - q[0], p[1] - q[1]))));
    const all = d1.concat(d2).sort((x, y) => x - y);
    return all[Math.min(all.length - 1, Math.floor(0.95 * all.length))] * 1000; // 归一化→‰
  }

  /* ---------------- 指标汇总 ---------------- */
  function compareRevisions(rA, rB) {
    const A = annotateMasks(rA.instances), B = annotateMasks(rB.instances);
    const m = matchSets(A, B, 0.5);
    const dice = m.pairs.map(p => p.dice);
    const hd = m.pairs.map(p => hd95(A[p.i].inst.pts, B[p.j].inst.pts));
    const tp = m.pairs.length;
    const fp = m.unmatchedB, fn = m.unmatchedA;
    const f1 = (2 * tp) / (2 * tp + fp + fn) || 0;
    return {
      meanDice: dice.length ? dice.reduce((a, b) => a + b, 0) / dice.length : 0,
      meanIoU: m.pairs.length ? m.pairs.reduce((a, p) => a + p.iou, 0) / m.pairs.length : 0,
      minDice: dice.length ? Math.min.apply(null, dice) : 0,
      meanHD95: hd.length ? hd.reduce((a, b) => a + b, 0) / hd.length : 0,
      detF1: f1,
      matched: tp, fp, fn
    };
  }

  /* ---- Krippendorff's α（名义，可缺测） ----
     与 analysis/pipeline/geometry.py:krippendorff_alpha_nominal 同口径：
     少于两个可配对单元返回 null（不是一个编造的 1.0 或 0.0）。 */
  function alphalNominal(units) {
    // units: [{labels: [l1,l2,l3]}]  null 表示该编码者在此单元缺测
    const pairable = units.filter(u => u.labels.filter(l => l != null).length >= 2);
    if (pairable.length < 2) return null;
    const values = [];
    const seen = Object.create(null);
    for (const u of pairable) {
      for (const l of u.labels) {
        if (l == null) continue;
        if (!seen[l]) { seen[l] = values.length; values.push(l); }
      }
    }
    if (values.length === 0) return null;
    const V = values.length;
    const o = [];
    for (let i = 0; i < V; i++) o.push(new Array(V).fill(0));
    let n = 0;
    for (const u of pairable) {
      const ls = u.labels.filter(l => l != null);
      const mu = ls.length;
      if (mu < 2) continue;
      n += mu;
      for (let a = 0; a < mu; a++) {
        for (let b = 0; b < mu; b++) {
          if (a === b) continue;
          o[seen[ls[a]]][seen[ls[b]]] += 1 / (mu - 1);
        }
      }
    }
    if (n === 0) return null;
    let sumDiag = 0, sumAll = 0;
    const nv = new Array(V).fill(0);
    for (let i = 0; i < V; i++) {
      for (let j = 0; j < V; j++) {
        sumAll += o[i][j];
        if (i === j) sumDiag += o[i][j];
        nv[i] += o[i][j];
      }
    }
    const Do = sumAll - sumDiag;
    let sumSq = 0;
    for (let i = 0; i < V; i++) sumSq += nv[i] * nv[i];
    const De = (n * n - sumSq) / (n - 1);
    if (De <= 1e-12) return 1;
    return 1 - Do / De;
  }

  /** 用匹配关系建立跨编码者的"同一实例"单元（并查集） */
  function buildUnits(revisions) {
    const nodes = [];
    const index = {};
    revisions.forEach((r, ci) => {
      r.instances.forEach((inst, ii) => {
        const key = ci + '#' + ii;
        index[key] = nodes.length;
        nodes.push({ coder: ci, inst: inst, parent: nodes.length });
      });
    });
    function find(x) { while (nodes[x].parent !== x) { nodes[x].parent = nodes[nodes[x].parent].parent; x = nodes[x].parent; } return x; }
    function union(a, b) { const ra = find(a), rb = find(b); if (ra !== rb) nodes[rb].parent = ra; }

    for (let i = 0; i < revisions.length; i++) {
      for (let j = i + 1; j < revisions.length; j++) {
        const A = annotateMasks(revisions[i].instances);
        const B = annotateMasks(revisions[j].instances);
        const m = matchSets(A, B, 0.5);
        for (const p of m.pairs) union(index[i + '#' + p.i], index[j + '#' + p.j]);
      }
    }
    const comps = {};
    nodes.forEach((n, i) => {
      const r = find(i);
      (comps[r] = comps[r] || []).push(n);
    });
    return Object.keys(comps).map(k => {
      const group = comps[k];
      const labels = revisions.map(() => null);
      revisions.forEach((_, ci) => {
        const mine = group.filter(n => n.coder === ci);
        if (!mine.length) return;
        const cnt = {};
        mine.forEach(n => cnt[n.inst.cls] = (cnt[n.inst.cls] || 0) + 1);
        labels[ci] = Object.keys(cnt).sort((a, b) => cnt[b] - cnt[a])[0];
      });
      return { labels: labels };
    });
  }

  /* 争议度 composite-v1：四分量加权、缺失分量重归一化而非记 0。
     与 analysis/pipeline/disagreement.py 同权重；confidence/preannotation
     在契约 M0 无数据来源，明确记缺失并把权重记入快照。 */
  const WEIGHTS = { iou: 0.50, attribute: 0.30, confidence: 0.10, preannotation: 0.10 };
  function clamp01(x) { return Math.max(0, Math.min(1, x)); }
  /* 缺失分量重归一化后返回实际生效权重，与 disagreement.py:_composite 一致 */
  function compositeScore(components) {
    const available = {}, missing = {};
    for (const k of Object.keys(WEIGHTS)) {
      if (components[k] === null || components[k] === undefined) {
        missing[k] = 'component not available in this payload';
      } else {
        available[k] = components[k];
      }
    }
    const keys = Object.keys(available);
    if (!keys.length) return { score: null, weights: {}, missing: missing };
    const total = keys.reduce((a, k) => a + WEIGHTS[k], 0);
    const weights = {};
    let num = 0;
    for (const k of keys) {
      weights[k] = WEIGHTS[k] / total;
      num += weights[k] * available[k];
    }
    return { score: clamp01(num), weights: weights, missing: missing };
  }
  function computeAgreement(revisions) {
    const pairs = [[0, 1], [0, 2], [1, 2]];
    const per = pairs.map(p => compareRevisions(revisions[p[0]], revisions[p[1]]));
    const meanDice = per.reduce((a, b) => a + b.meanDice, 0) / per.length;
    const meanIoU = per.reduce((a, b) => a + b.meanIoU, 0) / per.length;
    const meanF1 = per.reduce((a, b) => a + b.detF1, 0) / per.length;
    const meanHD = per.reduce((a, b) => a + b.meanHD95, 0) / per.length;
    const units = buildUnits(revisions);
    const alpha = alphalNominal(units);
    // 类别层面的完全一致比例；无可配对单元则为 null，不伪造 1.0
    let full = 0, counted = 0;
    units.forEach(u => {
      const ls = u.labels.filter(l => l != null);
      if (ls.length < 2) return;
      counted++;
      if (ls.every(l => l === ls[0])) full++;
    });
    const labelAgree = counted ? full / counted : null;
    const components = {
      iou: clamp01(1 - meanIoU),
      attribute: alpha === null ? null : clamp01(1 - alpha),
      confidence: null,
      preannotation: null
    };
    if (alpha === null) components.attribute = null;
    const composite = compositeScore(components);
    return {
      pairs: per, meanDice, meanIoU, meanF1, meanHD95: meanHD, alpha, labelAgree,
      units: units.length, controversy: composite.score,
      controversyComponents: components, controversyWeights: composite.weights,
      missingComponents: composite.missing,
      metrics_version: METRICS_VERSION, controversy_profile: CONTROVERSY_PROFILE
    };
  }

  /* ---------------- 预标注与模拟专家 ---------------- */
  function modelPreannotate(sample) {
    const rnd = mulberry32(sample.imageSeed + 991);
    let insts = sample.polys.map((p, i) => ({
      id: 'M-' + (i + 1), cls: p.cls,
      pts: jitter(scaleAbout(p.pts, 1.032, centroid(p.pts)[0], centroid(p.pts)[1]), rnd, 0.006)
    }));
    insts = insts.map(x => ({ id: x.id, cls: x.cls, pts: shift(x.pts, 0.0035, -0.0028) }));

    if (sample.stratum === 'borderline' || sample.stratum === 'clustered') {
      // 模型把粘连的一对合成一个（真实模型最常见的失败模式之一）
      const a = insts[0].pts, b = insts[1].pts;
      const hull = convexHull(a, b);
      insts = [{ id: 'M-1', cls: insts[0].cls, pts: hull }].concat(insts.slice(2));
    }
    if (sample.stratum === 'low_contrast') {
      // 低对比下漏检最小实例
      let mi = 0, ma = 1e9;
      insts.forEach((x, i) => { const a = area(x.pts); if (a < ma) { ma = a; mi = i; } });
      insts = insts.filter((_, i) => i !== mi);
    }
    return { coder: 'MODEL', engine: 'organoid-det-v0.9', instances: insts };
  }

  function scriptedExpert(sample, coder) {
    const seedAdd = coder === 'B' ? 41 : 83;
    const rnd = mulberry32(sample.imageSeed + seedAdd);
    const amp = coder === 'B' ? 0.0075 : 0.0145;
    let insts = sample.polys.map((p, i) => ({
      id: coder + '-' + (i + 1), cls: p.cls, pts: jitter(p.pts, rnd, amp)
    }));
    if (coder === 'C' && (sample.stratum === 'clustered' || sample.stratum === 'borderline')) {
      insts = [{ id: 'C-1', cls: insts[0].cls, pts: convexHull(insts[0].pts, insts[1].pts) }]
        .concat(insts.slice(2));
    }
    if (coder === 'C' && sample.stratum === 'low_contrast') {
      // 低对比时把碎片标成实性
      insts = insts.map(x => x.cls === 'DEBRIS' ? { id: x.id, cls: 'SOLID', pts: x.pts } : x);
    }
    return { coder: coder, instances: insts };
  }

  /* ---------------- 审计链：organoid-audit-v1 ----------------
     与 analysis/audit_spec.py、src/blockchain.rs 共享同一规范：
     SHA-256 作用于 sorted-key / compact / raw-UTF-8 的六字段规范 JSON。
     Python / Rust / JS 三方共读 tests/fixtures/audit_hash_vectors.json。 */
  const SPEC_VERSION = 'organoid-audit-v1';
  const METRICS_VERSION = 'organoid-metrics-v1';
  const CONTROVERSY_PROFILE = 'composite-v1';
  /* 整数上界刻意低于 FLOAT_MAX_ABS：1e15 在 JS 是整数、在 Python/Rust 是
     浮点（写成 1000000000000000.0），若放行会产生只在 JS 成立的摘要。 */
  const FLOAT_MIN_ABS = 1e-4, FLOAT_MAX_ABS = 1e15, MAX_INT = 999999999999999;
  function q4(x) { return (x === null || x === undefined) ? null : Math.round(x * 1e4) / 1e4; }
  function codepointCompare(a, b) {
    const A = Array.from(a), B = Array.from(b);
    for (let i = 0; i < Math.min(A.length, B.length); i++) {
      const ca = A[i].codePointAt(0), cb = B[i].codePointAt(0);
      if (ca !== cb) return ca - cb;
    }
    return A.length - B.length;
  }
  /* 规范 JSON：键按 Unicode codepoint 排序、无空白、非 ASCII 原样 UTF-8；
     浮点限于三语言格式一致域，整数限于 JS 安全非负整数——不合法即拒绝，
     绝不静默产出一个只在当前语言成立的摘要。 */
  function canon(v) {
    if (v === null || v === undefined) return 'null';
    if (typeof v === 'boolean') return v ? 'true' : 'false';
    if (typeof v === 'number') {
      if (!Number.isFinite(v)) throw new Error('organoid-audit-v1: 非有限浮点无规范形式');
      if (!Number.isInteger(v)) {
        const mag = Math.abs(v);
        if (mag !== 0 && (mag < FLOAT_MIN_ABS || mag >= FLOAT_MAX_ABS))
          throw new Error('organoid-audit-v1: 浮点超出跨语言安全域 [1e-4, 1e15)');
        return String(v);
      }
      if (v < 0 || v > MAX_INT) throw new Error('organoid-audit-v1: 整数须为非负且 < 1e15');
      return String(v);
    }
    if (typeof v === 'string') return JSON.stringify(v);
    if (Array.isArray(v)) return '[' + v.map(canon).join(',') + ']';
    if (typeof v === 'object') {
      const keys = Object.keys(v).sort(codepointCompare);
      return '{' + keys.map(k => JSON.stringify(k) + ':' + canon(v[k])).join(',') + '}';
    }
    throw new Error('organoid-audit-v1: 类型 ' + typeof v + ' 无规范 JSON 形式');
  }
  const SHA256_K = [
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
  ];
  function rotr(x, n) { return (x >>> n) | (x << (32 - n)); }
  function sha256Hex(message) {
    const bytes = typeof message === 'string'
      ? (typeof TextEncoder !== 'undefined' ? new TextEncoder().encode(message) : utf8Manual(message))
      : new Uint8Array(message);
    const padLen = ((bytes.length + 9 + 63) >> 6) << 6;
    const buf = new Uint8Array(padLen);
    buf.set(bytes);
    buf[bytes.length] = 0x80;
    const dv = new DataView(buf.buffer);
    const bitLen = bytes.length * 8;
    dv.setUint32(padLen - 8, Math.floor(bitLen / 0x100000000), false);
    dv.setUint32(padLen - 4, bitLen >>> 0, false);
    const H = [0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
    const w = new Uint32Array(64);
    for (let off = 0; off < padLen; off += 64) {
      for (let t = 0; t < 16; t++) w[t] = dv.getUint32(off + t * 4, false);
      for (let t = 16; t < 64; t++) {
        const s0 = rotr(w[t-15],7) ^ rotr(w[t-15],18) ^ (w[t-15] >>> 3);
        const s1 = rotr(w[t-2],17) ^ rotr(w[t-2],19) ^ (w[t-2] >>> 10);
        w[t] = (w[t-16] + s0 + w[t-7] + s1) >>> 0;
      }
      let a=H[0], b=H[1], c=H[2], d=H[3], e=H[4], f=H[5], g=H[6], h=H[7];
      for (let t = 0; t < 64; t++) {
        const S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
        const ch = (e & f) ^ (~e & g);
        const t1 = (h + S1 + ch + SHA256_K[t] + w[t]) >>> 0;
        const S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
        const maj = (a & b) ^ (a & c) ^ (b & c);
        const t2 = (S0 + maj) >>> 0;
        h = g; g = f; f = e; e = (d + t1) >>> 0;
        d = c; c = b; b = a; a = (t1 + t2) >>> 0;
      }
      H[0]=(H[0]+a)>>>0; H[1]=(H[1]+b)>>>0; H[2]=(H[2]+c)>>>0; H[3]=(H[3]+d)>>>0;
      H[4]=(H[4]+e)>>>0; H[5]=(H[5]+f)>>>0; H[6]=(H[6]+g)>>>0; H[7]=(H[7]+h)>>>0;
    }
    return H.map(x => ('00000000' + x.toString(16)).slice(-8)).join('');
  }
  function utf8Manual(str) {
    const out = [];
    for (let i = 0; i < str.length; i++) {
      let c = str.charCodeAt(i);
      if (c >= 0xd800 && c <= 0xdbff && i + 1 < str.length) {
        const lo = str.charCodeAt(i + 1);
        if (lo >= 0xdc00 && lo <= 0xdfff) {
          c = 0x10000 + ((c - 0xd800) << 10) + (lo - 0xdc00); i++;
        }
      }
      if (c < 0x80) out.push(c);
      else if (c < 0x800) out.push(0xc0 | (c >> 6), 0x80 | (c & 0x3f));
      else if (c < 0x10000) out.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
      else out.push(0xf0 | (c >> 18), 0x80 | ((c >> 12) & 0x3f), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
    }
    return new Uint8Array(out);
  }
  function canonicalPreimage(index, timestamp, operation, details, prev_hash, nonce) {
    if (typeof operation !== 'string' || typeof timestamp !== 'string' || typeof (prev_hash || '') !== 'string')
      throw new Error('organoid-audit-v1: operation/timestamp/prev_hash 必须是字符串');
    return canon({
      details: details || {}, index: index, nonce: nonce || 0,
      operation: operation, prev_hash: prev_hash || '', timestamp: timestamp
    });
  }
  function canonicalHash(index, timestamp, operation, details, prev_hash, nonce) {
    return sha256Hex(canonicalPreimage(index, timestamp, operation, details, prev_hash, nonce));
  }
  function canonicalHashPayload(value) { return sha256Hex(canon(value)); }

  function newChain() { return { entries: [], prev: '0', spec_version: SPEC_VERSION }; }
  function pushAudit(chain, actor, event, payload) {
    const details = Object.assign({}, payload || {});
    delete details._at;
    details.actor = actor;
    const index = chain.entries.length;
    const timestamp = (payload && payload._at) || nowISO();
    const block = {
      index: index, timestamp: timestamp, operation: event, details: details,
      prev_hash: chain.prev, nonce: 0, spec_version: SPEC_VERSION
    };
    block.hash = canonicalHash(index, timestamp, event, details, chain.prev, 0);
    chain.entries.push(block);
    chain.prev = block.hash;
    return block;
  }
  function verifyChain(chain) {
    let prev = '0';
    for (let i = 0; i < chain.entries.length; i++) {
      const e = chain.entries[i];
      if (e.index !== i || e.prev_hash !== prev || e.spec_version !== SPEC_VERSION)
        return { ok: false, badAt: i + 1 };
      let expect;
      try { expect = canonicalHash(e.index, e.timestamp, e.operation, e.details, e.prev_hash, e.nonce || 0); }
      catch (_) { return { ok: false, badAt: i + 1 }; }
      if (e.hash !== expect) return { ok: false, badAt: i + 1 };
      prev = e.hash;
    }
    return { ok: true, badAt: 0 };
  }

  function nowISO() { return new Date().toISOString().replace(/\.\d{3}Z$/, 'Z'); }
  function fmtDur(ms) {
    const s = Math.max(0, Math.round(ms / 1000));
    return Math.floor(s / 60) + ':' + ('0' + (s % 60)).slice(-2);
  }

  global.ORG = {
    TAXONOMY, CLS, STRATA,
    SPEC_VERSION, METRICS_VERSION, CONTROVERSY_PROFILE, WEIGHTS,
    mulberry32, blob, centroid, area, convexHull,
    buildSamples, renderFluoro, drawInstances,
    modelPreannotate, scriptedExpert,
    polyMask, maskIoU, diceOf, matchSets, compareRevisions, computeAgreement,
    alphalNominal, buildUnits, hd95,
    canon, sha256Hex, canonicalPreimage, canonicalHash, canonicalHashPayload,
    newChain, pushAudit, verifyChain, nowISO, fmtDur, q4
  };
})(window);
