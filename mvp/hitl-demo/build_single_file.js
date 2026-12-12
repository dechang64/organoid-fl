#!/usr/bin/env node
/**
 * 从四文件版（index.html + styles.css + data.js + app.js）生成外发用单文件版。
 *
 * 四文件版是唯一权威源；单文件版是派生产物，任何 JS/CSS 改动后都必须重跑本脚本，
 * 否则 CI 的 `--check` 会失败。这一点 historically 被忽略过一次：README 里的内联
 * 命令漏了两行 data.js/app.js 分隔注释，导致仓库提交物与重生成结果差 47 字节
 * （F-09）。现在生成逻辑只存在于这里，README 直接引用本脚本。
 *
 * 用法：
 *   node mvp/hitl-demo/build_single_file.js          # 重新生成单文件版
 *   node mvp/hitl-demo/build_single_file.js --check  # 仅校验是否同步（CI 用）
 */
const fs = require('fs');
const path = require('path');

const DIR = __dirname;
const OUT_NAME = '类器官标注平台_HITL_MVP_单文件.html';
const read = (name) => fs.readFileSync(path.join(DIR, name), 'utf8');

function build() {
  let html = read('index.html');
  const css = read('styles.css');
  const data = read('data.js');
  const app = read('app.js');

  const cssTag = '<link rel="stylesheet" href="styles.css">';
  const jsTags = '<script src="data.js"></script>\n<script src="app.js"></script>';
  if (!html.includes(cssTag)) throw new Error('index.html 缺少 styles.css 引用');
  if (!html.includes(jsTags)) throw new Error('index.html 缺少 data.js/app.js 引用');

  html = html.replace(cssTag, `<style>\n${css}\n</style>`);
  html = html.replace(
    jsTags,
    `<script>\n/* ==== data.js ==== */\n${data}\n</script>\n` +
      `<script>\n/* ==== app.js ==== */\n${app}\n</script>`,
  );
  return html;
}

const generated = build();
const outPath = path.join(DIR, OUT_NAME);

if (process.argv.includes('--check')) {
  if (!fs.existsSync(outPath)) {
    console.error(`FAIL ${OUT_NAME} 不存在，请运行 node build_single_file.js`);
    process.exit(1);
  }
  const committed = read(OUT_NAME);
  if (generated !== committed) {
    console.error(`FAIL ${OUT_NAME} 与四文件版不同步，请运行 node build_single_file.js 重新生成`);
    process.exit(1);
  }
  console.log(`PASS ${OUT_NAME} 与四文件版同步（${generated.length} chars）`);
} else {
  fs.writeFileSync(outPath, generated);
  console.log(`written ${OUT_NAME} (${generated.length} chars)`);
}
