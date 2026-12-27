/* 契约层口径一致性回归（Node 原生，无浏览器依赖）
 *
 * 覆盖 F-03（organoid-audit-v1 跨语言共享向量）、F-05（α 可配对单元守卫）、
 * F-07（composite-v1 权重与缺失分量重归一化）。CI 里与浏览器 e2e 并行执行；
 * 本机即使浏览器不可用也能机器验证口径不漂移。
 */
const fs = require('fs');
const path = require('path');
const assert = require('assert');

/* 最小 2D canvas stub：只实现 polyMask 用到的扫描线奇偶填充，
   使 computeAgreement 能在无 DOM 的 Node 环境跑完整几何流程。 */
global.document = {
  createElement() {
    const cv = { width: 200, height: 200 };
    cv.getContext = () => {
      let pts = [];
      return {
        set fillStyle(_) {},
        beginPath() { pts = []; },
        moveTo(x, y) { pts.push([x, y]); },
        lineTo(x, y) { pts.push([x, y]); },
        closePath() {},
        fill() {},
        getImageData(_x, _y, w, h) {
          const data = new Uint8ClampedArray(w * h * 4);
          for (let py = 0; py < h; py++) {
            const yc = py + 0.5, xs = [];
            for (let i = 0; i < pts.length; i++) {
              const [x1, y1] = pts[i], [x2, y2] = pts[(i + 1) % pts.length];
              if ((y1 <= yc && y2 > yc) || (y2 <= yc && y1 > yc)) {
                xs.push(x1 + (yc - y1) * (x2 - x1) / (y2 - y1));
              }
            }
            xs.sort((a, b) => a - b);
            for (let k = 0; k + 1 < xs.length; k += 2) {
              const lo = Math.max(0, Math.ceil(xs[k] - 0.5));
              const hi = Math.min(w - 1, Math.floor(xs[k + 1] - 0.5));
              for (let px = lo; px <= hi; px++) data[(py * w + px) * 4 + 3] = 255;
            }
          }
          return { data };
        }
      };
    };
    return cv;
  }
};

global.window = global;
require('../data.js');
const O = global.ORG;

let pass = 0, fail = 0;
function check(name, fn) {
  try { fn(); console.log('PASS ' + name); pass++; }
  catch (e) { console.log('FAIL ' + name + ' — ' + e.message); fail++; }
}

const vectorsPath = path.resolve(__dirname, '..', '..', '..', 'tests', 'fixtures', 'audit_hash_vectors.json');
const vectors = JSON.parse(fs.readFileSync(vectorsPath, 'utf8'));

// ===== F-03: 与 Python / Rust 共享的 organoid-audit-v1 向量 =====
check('SPEC_VERSION = organoid-audit-v1', () => {
  assert.strictEqual(O.SPEC_VERSION, vectors.spec_version);
});
for (const v of vectors.vectors) {
  check('VECTOR ' + v.name + ' (preimage + sha256)', () => {
    assert.strictEqual(
      O.canonicalPreimage(v.index, v.timestamp, v.operation, v.details, v.prev_hash, v.nonce),
      v.preimage
    );
    assert.strictEqual(
      O.canonicalHash(v.index, v.timestamp, v.operation, v.details, v.prev_hash, v.nonce),
      v.sha256
    );
  });
}
check('canon rejects out-of-domain floats (cross-language safety)', () => {
  assert.throws(() => O.canon({ tiny: 0.00001 }));
  assert.throws(() => O.canon({ huge: 1e15 }));
  assert.throws(() => O.canon({ bad: NaN }));
});
check('canon keeps raw UTF-8 and codepoint-sorted keys', () => {
  assert.strictEqual(O.canon({ label: '类器官', emoji: '😀' }), '{"emoji":"😀","label":"类器官"}');
});
check('chain block shape and linkage', () => {
  const c = O.newChain();
  assert.strictEqual(c.prev, '0');
  const b0 = O.pushAudit(c, '系统', 'TASK_PUBLISHED', { sample: 'S-001' });
  assert.strictEqual(b0.index, 0);
  assert.strictEqual(b0.spec_version, O.SPEC_VERSION);
  assert.strictEqual(b0.details.actor, '系统');
  assert.match(b0.hash, /^[0-9a-f]{64}$/);
  const b1 = O.pushAudit(c, 'expert:A', 'REVISION_SUBMITTED', { coder: 'A' });
  assert.strictEqual(b1.prev_hash, b0.hash);
  assert.strictEqual(c.prev, b1.hash);
  assert.deepStrictEqual(O.verifyChain(c), { ok: true, badAt: 0 });
});
check('chain detects tampered details / broken spec_version', () => {
  const c = O.newChain();
  O.pushAudit(c, '系统', 'TASK_PUBLISHED', { sample: 'S-001' });
  O.pushAudit(c, 'expert:A', 'REVISION_SUBMITTED', { coder: 'A' });
  const tampered = JSON.parse(JSON.stringify(c));
  tampered.entries[1].details.coder = 'B';
  assert.strictEqual(O.verifyChain(tampered).ok, false);
  assert.strictEqual(O.verifyChain(tampered).badAt, 2);
  const wrongVer = JSON.parse(JSON.stringify(c));
  wrongVer.entries[0].spec_version = 'legacy';
  assert.strictEqual(O.verifyChain(wrongVer).ok, false);
});
check('payload_hash is SHA-256 of canonical JSON', () => {
  const payload = [{ id: 'A-1', cls: 'CYSTIC', pts: [[0.1, 0.2]] }];
  assert.strictEqual(O.canonicalHashPayload(payload), O.sha256Hex(O.canon(payload)));
  assert.match(O.canonicalHashPayload(payload), /^[0-9a-f]{64}$/);
});

// ===== F-05: α 可配对单元守卫 =====
check('alpha returns null when < 2 pairable units', () => {
  assert.strictEqual(O.alphalNominal([]), null);
  assert.strictEqual(O.alphalNominal([{ labels: ['CYSTIC', 'CYSTIC', 'CYSTIC'] }]), null);
  assert.strictEqual(O.alphalNominal([{ labels: [null, null, null] }]), null);
});
check('alpha agrees with contract on 2+ pairable units', () => {
  assert.strictEqual(O.alphalNominal([
    { labels: ['CYSTIC', 'CYSTIC'] }, { labels: ['SOLID', 'SOLID'] }
  ]), 1);
  assert.strictEqual(O.alphalNominal([
    { labels: ['CYSTIC', 'SOLID'] }, { labels: ['SOLID', 'CYSTIC'] }
  ]), -0.5);
});

// ===== F-07: composite-v1 权重与缺失分量重归一化 =====
check('composite-v1 weights match analysis/pipeline/disagreement.py', () => {
  assert.strictEqual(O.METRICS_VERSION, 'organoid-metrics-v1');
  assert.strictEqual(O.CONTROVERSY_PROFILE, 'composite-v1');
  assert.deepStrictEqual(O.WEIGHTS, {
    iou: 0.50, attribute: 0.30, confidence: 0.10, preannotation: 0.10
  });
});
check('computeAgreement reports composite snapshot and does not fabricate alpha', () => {
  const sq = (x, y) => [[x, y], [x + 0.08, y], [x + 0.08, y + 0.08], [x, y + 0.08]];
  const rev = (coder, dx, c1, c2) => ({
    coder,
    instances: [
      { id: coder + '-1', cls: c1, pts: sq(0.1 + dx, 0.1) },
      { id: coder + '-2', cls: c2, pts: sq(0.5 + dx, 0.5) }
    ]
  });
  // 两个可配对单元：单元1 有分歧、单元2 一致 → α 有定义而非 null
  const ag = O.computeAgreement([
    rev('A', 0, 'CYSTIC', 'SOLID'),
    rev('B', 0, 'CYSTIC', 'SOLID'),
    rev('C', 0, 'SOLID', 'SOLID')
  ]);
  assert.strictEqual(ag.metrics_version, O.METRICS_VERSION);
  assert.strictEqual(ag.controversy_profile, O.CONTROVERSY_PROFILE);
  assert.ok(ag.alpha !== null && Number.isFinite(ag.alpha));
  assert.strictEqual(Object.keys(ag.controversyWeights).length, 2);
  assert.ok(Math.abs(ag.controversyWeights.iou - 0.625) < 1e-12);
  assert.ok(Math.abs(ag.controversyWeights.attribute - 0.375) < 1e-12);
  assert.ok(Math.abs(ag.controversyWeights.iou + ag.controversyWeights.attribute - 1) < 1e-12);
  assert.deepStrictEqual(Object.keys(ag.missingComponents).sort(), ['confidence', 'preannotation']);
  const expected = (0.625 * ag.controversyComponents.iou) + (0.375 * ag.controversyComponents.attribute);
  assert.ok(Math.abs(ag.controversy - expected) < 1e-12);
});

console.log('----');
console.log('pass=' + pass + ' fail=' + fail);
process.exit(fail ? 1 : 0);
