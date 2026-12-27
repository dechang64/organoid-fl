# HITL MVP 端到端回归

`e2e_regression.js`：23 项断言，覆盖 PRD v7.1 10.8 记录的两轮审计修复。

运行（依赖锁定在本目录 `package.json` / `package-lock.json`）：
```bash
cd mvp/hitl-demo/tests
npm ci            # 从 lock 可复现安装
npm run test:parity  # 22 条契约口径断言（Node 原生，无需浏览器）
npm test          # 23 条浏览器 e2e 断言
```
浏览器路径自动探测本机 Edge/Chrome；也可用环境变量显式指定：
```bash
PUPPETEER_EXECUTABLE_PATH=/path/to/chrome npm test
```
CI（`.github/workflows/ci.yml` 的 `hitl-e2e` job）用 `browser-actions/setup-chrome` 提供浏览器，并额外校验单文件版同步：`node mvp/hitl-demo/build_single_file.js --check`。

覆盖面：
- A1–A4 复核台与契约抽屉的投影（P-09）
- E1–E4 盲读期抽屉投影：同伴修订/分歧快照不出现（P-01 / S-12）
- G1–G2 总览审计链按角色投影（S-12）
- B0–B5 主流程 + 跨样本草稿隔离
- F1–F2 模型排序全生命周期可见性（P-01：对领域专家全程不可见）
- H1–H2 仲裁台角色守卫
- D1–D4 NEEDS_IMPROVEMENT 状态机与重开路径（PRD 4.8 / 4.9）

`contract_parity.test.js`：22 条契约口径断言（无需浏览器），覆盖 `organoid-audit-v1` 12 条跨语言共享向量、链篡改/spec_version、SHA-256 内容哈希、`alphalNominal` 的 `<2 可配对单元 → null` 守卫、`composite-v1` 四分量权重与重归一化。

产品化时按 PRD 10.9 迁移为 Playwright 用例纳入 CI。
