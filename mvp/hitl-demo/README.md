# HITL 标注流水线 MVP（演示版）

对应《PRD v7 HITL 流水线》《实施方案 v1》的可交互演示。**纯前端、零依赖、无构建**——直接用浏览器打开 `index.html`（或单文件版 `类器官标注平台_HITL_MVP_单文件.html`）即可。

## 文件

| 文件 | 说明 |
|---|---|
| `index.html` + `styles.css` + `data.js` + `app.js` | 开发用四文件版（改代码改这套） |
| `类器官标注平台_HITL_MVP_单文件.html` | 外发/演示用单文件版（CSS/JS 已内联，与四文件版内容一致） |

重新生成单文件版（四文件版是唯一权威源）：

```bash
node build_single_file.js          # 重新生成
node build_single_file.js --check  # 校验是否同步（CI 用，不同步则 exit 1）
```

脚本会写入 data.js / app.js 的分隔注释；历史上这里用内联命令手工拼接，漏掉注释导致提交物差 47 字节（F-09），现已固化到脚本、禁止再手工拼。

## 演示动线

1. **总览** → 隔离集面板、任务看板
2. **盲读台** → 画轮廓（或「快速填入示例」），界面不含任何模型字段
3. **揭示** → 三份修订并列 + 按像素分歧图 + 配对 Dice/F1/HD95 + Krippendorff's α
4. **仲裁台** → 选择修订、理由码必填；选了模型排序末位的会触发条件复核
5. **条件复核** → 复核专家先锁定独立意见，才能看到首席结论
6. **定稿** → 门槛 PASS；切到教学模板再导出会被硬拦截

快速跳转：URL 加 `#auto=blind|reveal|adj|cosign|final|blocked`。

## 实现边界（诚实声明）

- 样本图像为**程序化合成**（确定性种子，mulberry32），非真实显微图像。
- 指标为**真实几何计算**：200px 掩膜栅格化 → IoU≥0.5 贪心匹配 → 配对 Dice/F1/HD95；α 经「IoU 连通分量 + 并查集」建跨编码者单元后按名义尺度计算（可缺测），非对真值循环论证。
- 专家 B/C 为脚本化模拟（真值 + 不同幅度形变；C 在粘连层合并实例、低对比层改变类别）。
- 审计链已对齐 `organoid-audit-v1`：同步纯 JS SHA-256 + 六字段规范 JSON（键按 codepoint 排序、compact、原样 UTF-8、受限浮点域），Python / Rust / JS 三方共享 `tests/fixtures/audit_hash_vectors.json` 12 条向量全部一致。
- 争议度采用 `composite-v1`（iou 0.50 / attribute 0.30 / confidence 0.10 / preannotation 0.10，缺失分量重归一化并记录实际权重），`metrics_version=organoid-metrics-v1`；Krippendorff α 在可配对单元 < 2 时返回 `null`，不伪造 1.0。

## 下一步

- 多边形顶点编辑与撤销栈（当前只能重画）
- 导出契约 JSON 下载
- S-002~S-005 全链路演示聚焦
- 与本仓库契约层的真实服务端对接已完成：见 `analysis/server/ui/` 的**服务端多角色控制台**（FastAPI `/ui`）。演示版保留本地合成数据用于离线演示；产品形态以服务端控制台为准——token 鉴权、无角色下拉框、投影由 `view_task()` 在数据层完成。
