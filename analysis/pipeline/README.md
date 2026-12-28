# analysis/pipeline — 写路径、读路径与分歧分析

M0 冻结了契约（`analysis/contracts/`），这里是按契约跑起来的部分。

| 里程碑 | 范围 | 出口 | 状态 |
| --- | --- | --- | --- |
| M1 | 创建任务 → 发布 → 盲读提交 → 落库 → 写审计 → 读回 | 单测 / 静态检查 / 跨语言哈希 / 重启不丢 | 完成（`abedad1`） |
| M2 | 盲读工作台（受限投影）、分歧分析、指标矩阵、入湖困难层打标 | P-01 / P-02 / P-06 | 完成 |

## 模块

| 文件 | 职责 |
| --- | --- |
| `store.py` | SQLite：通用实体表（契约层已冻结 schema，SQL 不重复定义）、内容寻址 blob、每样本状态缓存 |
| `chain.py` | 持久审计链，永不截断；块只装 id 与哈希，哈希由 `analysis.audit_spec.canonical_hash` 产生 |
| `service.py` | 写路径 + **投影读路径**。唯一应当被调用方使用的入口 |
| `geometry.py` | 几何载荷格式（`organoid-geometry-v1`）、栅格化、IoU 匹配、Dice/HD95/ASSD、Krippendorff α |
| `disagreement.py` | 一次分歧计算：配对矩阵、α+自助法区间、一致率、争议度、分歧图 |
| `stratum.py` | 入湖困难层打标：规则注册表 + 信号契约 + Q-07 闸门 |

## 载荷格式（`organoid-geometry-v1`）

```json
{"format": "organoid-geometry-v1", "width": 200, "height": 200,
 "instances": [{"id": "i1", "class_key": "organoid", "polygon": [[x, y], ...],
                "confidence": 0.9}]}
```

`rect: [x0, y0, x1, y1]` 是等价简写。三条硬规则：

1. **格式串不匹配即拒**。容忍未知字段的读法会让新字段静默丢失，而"丢失"与"对端从未发送"在日志里不可区分。
2. **越界坐标即拒，不裁剪**。裁剪等于悄悄移动标注，之后所有指标测的都是移动后的版本。
3. **零面积实例即拒**。"这个对象不存在"应当由空 `instances` 表达，而不是由一个面积为 0 的实例表达——后者在下游是一个匹配失败的假阴性。

`submit_blind` 在**写入边界**解析载荷。一个指标层无法测量的产物会让仲裁在几天后卡住，而那时能改的人已经走了。

## 指标口径（PRD 6.1）

| 指标 | 取值 | 本仓库的约定 |
| --- | --- | --- |
| 检测一致性 | IoU ≥ 0.5 贪心一对一匹配 → F1 | 贪心而非匈牙利：阈值本身就是决策，按 IoU 降序取匹配更接近人工判读 |
| 逐对象 Dice/IoU | 匹配对上计算 | Dice = 2\|A∩B\|/(\|A\|+\|B\|)，像素中心采样（与 `morphometrics` 一致，避免半像素偏置） |
| HD95 / ASSD | 双向表面距离**合并**取 95 分位 | 不取两个方向分位数的最大值——那不是 Hausdorff 分布的 95 分位 |
| Krippendorff α | 名义量、允许缺测 | **少于两个可配对单元返回 `None`**：一个单元不是"一致"的小样本，而是没有证据；返回 0 或 1 都会被下游阈值当成数据 |
| 自助法区间 | 单元重采样，固定种子 `20261105` | PRD 4.5 要求可复现；时钟种子做不到 |
| 原始一致率 / 阳性·阴性一致率 | 分列报告 | 应对 Kappa 悖论：单一系数会掩盖"阳性一致但阴性不一致" |
| DET / TRA | 序列任务 | **未实现**：当前载荷是单帧几何，没有 track_id 语义。跨站点一致性同样未实现（联邦侧） |

## 争议度（composite-v1）

四项加权：`iou 0.50 / attribute 0.30 / confidence 0.10 / preannotation 0.10`。

- **权重是占位**，PRD 未给数。快照里同时写入 `controversy_profile` 与实际使用的权重，因此不同 profile 的分数不可比，且可事后重算。
- **缺失分量不按 0 计**。预标注本体尚无实体（M0 已记录的 `PreAnnotation` 缺口），置信度也不是每个客户端都送。缺失分量写进 `missing_components`，其余权重**重新归一**。把缺失当 0 会让"没有预标注"的样本显得更不争议，而复核触发条件正是争议度 Top 10%——于是触发与否取决于客户端恰好发了哪些字段。
- PRD 4.5 的验收"Top-20 命中率 ≥ 80%"**现在无法评估**：它需要首席的"确有争议"认定，即 M3 的 Adjudication。M3 落地后是一条回溯计算，不需要改这里的存储格式。

## 补充修订与指标集的关系（P-06）

`supplement()` 只写**新**修订（`revision_no=2`、`is_blind_read=false`、`derived_from` 指向盲读修订），盲读修订从此不再被写，P-06 因此在结构上成立而非靠约定。

**指标集只用盲读修订。** 补充修订产生于作者已看到他人结论之后，纳入 α 会把依赖性观测当作独立观测，数字看起来是一致性，实际测的是别的东西。所以补充修订**不触发**重算；它作为证据在仲裁视图里与盲读修订并列展示。

## 困难层（D-08 / Q-07）

`label_stratum()` 在入湖时打标，且只在样本进入盲读前允许——事后打标等于用标注结果去推断它本应预测的难度。

- **没有任何默认层**：信号缺失即拒绝（`StratumRuleError`），研究模板在 `publish` 时校验每个样本都有标签，缺失则发布失败。
- 系统只注册一个规则 `provisional_v1`，标记为 `provisional`，**必须显式 `allow_provisional=True` 才能使用**。Q-07 未定，规则信号与阈值都是占位；这样做的目的是让"我们在用一个未定案的规则"成为一次有署名、有 `rule_version`、有 `signal_snapshot` 的显式行为，而不是默认值。

## 读路径（P-01）

`view_task()` 是客户端唯一应当调用的读接口；`read_back()` 是给校验器的，**故意返回全部**，给客户端就是 MVP 那 11 处泄露的成因——"视图会过滤"不是控制。

- 投影在**数据层**执行：无权查看的段落**不出现**，而不是被置空。客户端收到 `None` 会学会容忍并渲染占位符，忘掉一个分支，占位符就变成了答案。
- 投影函数 `project_task()` 同时服务实时 API 与导出信封。两条路径若各写一遍，迟早对"谁能看什么"给出不同答案，而差异只会在渗透测试里被发现。
- **逐样本状态是入参**，不从 `Task.state` 聚合推导。一个进行中的任务本来就有样本处于不同阶段；用聚合状态推导会把揭示态载荷发给仍在盲读的样本。

## 这轮撞到的 PRD 冲突

1. **3.2 与 4.5 冲突：揭示后领域专家能否看到另外两份修订。✅ 已裁决（2026-11-05，用户拍板：按 4.5）。**
   3.2 权限矩阵写「查看他人盲读内容：领域专家 — 否」（无条件）；4.5 写「向三位专家同时揭示：模型预标注、三份修订、分歧区域高亮」。
   M2 先按更严的 3.2 实现，裁决后改为 4.5 口径：**持有该样本 Assignment 的领域专家在非盲读阶段看到同伴修订与分歧记录**（`visibility_for()` 新增 `assigned_to_sample` 入参，`project_task` 按 Assignment 归属传入）。两条边界随之固定：未被分配到该样本的专家仍什么都看不到（揭示不是浏览整个任务的通行证）；首席维持 3.2 口径（分歧分析出来说了才算），教学模板的 ANNOTATOR 不在 4.5「三位专家」范围内、维持受限。D-03 不受影响：模型排序对专家任何阶段都不可见。

2. **4.6 状态表要求 IN_REVIEW 的前置是「分歧分析已出」，但 12 条工作流边的 `begin_review` 守卫只有 `revealed`。**
   M2 在服务层补了这道检查：`reveal()` 在冗余 N ≥ 2 时先确保分歧记录存在，失败则拒绝揭示并说明原因。状态机本身不改——改边表要重算 110 个有序对，而这条约束是"揭示前先算"，属于服务编排而非状态可达性。

3. **`AWAITING_ADJUDICATION` 的入口（`request_adjudication`，守卫 `supplements_collected`）按 PRD 属于 S4，M2 未实现。** 补充修订的"收齐"因此还没有闭环动作；M3 需要新增一个事实列（`sample_states` 已是缓存，加列即可）与一次首席显式关闭窗口的操作。

## M3 进展与余项（按依赖排序）

1. ✅ `Adjudication` 写入路径：`request_adjudication` 从实体推导 `supplements_collected`（不新增状态缓存列）、`adjudicate` 校验平台裁决角色 / 理由码与签名必填 / 选定盲读修订（P-03 / P-05），并把裁决接入 `view_task` 投影。尚未覆盖合并/重标/退回三种动作与 D-09 条件复核（`AWAITING_COSIGN` 保持默认关闭）。
2. ✅ 条件复核（D-09 / P-09）：`CosignPolicy` 默认关闭；显式开启后，四条触发（项目内争议度 Top 10%、α 低于 N 档下限、首席选模型排序末位、自行重标）由 `adjudicate` 计算并让状态机自动走 `request_cosign`（平台步骤，首席不能自选是否复核）。`lock_cosign_choice` → `reveal_cosign` → `decide_cosign` 与 `Cosign` 实体共同保证 P-09：未锁定独立选择且未揭示前，投影层不返回首席结论、理由或预标注。
3. ✅ 导出与入库闸门：`build_export_envelope` / `export_training_set` 从 store 组装闭环信封，`verify()` 与 `check_training_export()` 双闸门 fail-closed；教学模板或 ANNOTATOR 来源修订均被拒。`admit_to_dataset` 按 `GatePolicy` 的 D-07 分档阈值判定 `IN_DATASET` 或 `NEEDS_IMPROVEMENT`，未达标返回具体失败维度；α 不可定义或门槛未标定一律 fail-closed。
4. ⬜ 争议度 Top-10% 分位的项目内分布已由 `_project_controversy_scores()` 接入 D-09；PRD 4.5 验收「Top-20 命中率 ≥ 80%」的首席「确有争议」回溯标注与统计仍待项目侧数据。

## 策略配置（D-07 / D-09）

两个策略存 `SQLiteStore` 的 meta 表并写审计块，不藏在代码默认值里：

- `CosignPolicy(enabled=False, top_fraction=0.10, alpha_min_by_n={})`：默认关闭，开启须 PROJECT_OWNER 显式署名。
- `GatePolicy(thresholds_by_n={})`：按冗余 N 分别标定，缺 N 档配置直接拒绝入库，不跨 N 借用阈值。

## 服务端多角色 API（`analysis/server/`）

FastAPI 切片把上面的写/读/导出能力暴露为 HTTP，**身份来自 HMAC 签名 bearer token，角色来自持久化 Assignment 或签名平台角色**，不存在前端传 `viewer_role` 的入口：

- `POST /auth/token` 签发；`ORGANOID_API_SECRET` 缺失即拒绝启动，无默认密钥。`GET /api/v1/me` 只读返回签名身份与平台角色，不提供角色切换。
- `GET /api/v1/tasks` 只列出该 caller 实际有权打开的任务；`GET /api/v1/tasks/{id}/view` 只返回 `view_task()` 投影；`/matrix`、`/audit` 限复核角色；`/export` 限 PROJECT_OWNER 且过 P-11 闸门。
- 写路径：`POST /api/v1/tasks`、`/api/v1/tasks/{id}/publish`，以及 `/api/v1/tasks/{id}/samples/{sid}/{stratum,submit,supplement,reveal,request-adjudication,adjudicate,admit-to-dataset}`。
- 条件复核：`POST /api/v1/projects/{pid}/policies/{cosign,gate}`（PROJECT_OWNER）；`POST /api/v1/tasks/{id}/samples/{sid}/cosign/{lock,reveal,decide}`（平台 COSIGNER，P-09 顺序由服务端推导）。
- 控制台：`GET /ui` 提供零依赖静态前端（`analysis/server/ui/`），**无角色下拉框**，登录后只渲染服务端投影对象，写操作与导出全部走真实 API；服务端拒绝即显示拒绝原因。
- 启动：`uvicorn analysis.server.app:default_app --factory`（依赖见 `requirements-server.txt`；需设置 `ORGANOID_API_SECRET`、`ORGANOID_API_ACCOUNTS` 与 `ORGANOID_DB_PATH`）。
