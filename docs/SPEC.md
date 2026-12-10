# caustify_align 数据与接口规范

## 1. 核心数据契约

### 1.1 采样记录 (`LiquorSampleRow`)

| 字段 | 类型 | 说明 | 约束 |
|---|---|---|---|
| `sample_uid` | `str` | 工段采样唯一编号 | 空字符串视为无效填充槽 |
| `vat_code` | `str` | 苛化槽编号（如 `VAT-A`） | 非空 ASCII 标识 |
| `sampled_ts` | `int` | Unix 秒级采样时间戳 | 须落在 `[window_start_ts, window_end_ts]` |
| `tta_g_l` | `float \| None` | 总滴定碱浓度 (g/L) | `-9999.0` / `NaN` / `None` 为缺失哨兵 |
| `lime_ratio` | `float \| None` | 生石灰投加比 | 同上 |
| `slaker_temp_c` | `float \| None` | 消化槽温度 (°C) | 同上 |
| `mud_solids_pct` | `float \| None` | 绿泥固含量 (%) | `>= tail_mud_solids_floor` 触发长尾工况识别 |
| `caustic_pct` | `float` | 实测苛化率 (%) | 物理区间 `[45.0, 96.0]` |
| `is_padded` | `bool` | 填充槽位标记 | `True` 时严格零贡献 |

### 1.2 规则版本与检查点 (`vat_ledger`)

- `caustic_rule_revisions`：保存 `rule_version`、`feature_centers_json`、`feature_scales_json`、`learning_rate`、`weight_decay`、`max_grad_norm`、`is_active`。
- `slaker_checkpoints`：保存 `checkpoint_id`、`state_revision`（单调递增乐观锁版本）、`rule_version`、`weights_json`、`bias`、`active_samples`、`parent_checkpoint_id`、`batch_id`。
- `batch_idempotency_log`：以 `batch_id` 为主键，记录首次提交的 `checkpoint_id`、`payload_digest`（覆盖规则代次、时间窗与全部解析记录的规范指纹）、`response_summary_json` 与完整 `response_json`；相同 `batch_id` 且指纹一致的重试直接回放原回执（含 `checkpoint`、`summary`、`verdicts`、去重裁定），`idempotent_replay=true`。
- `sample_dedup_decisions`：每个批次内每个重复 `sample_uid` 组一行，保存 `resolution_code`（`EXACT_DUPLICATE` / `CONFLICT_ROBUST_CONSENSUS` / `CONFLICT_RETEST_PREFERRED`）、`rule_code`、胜出行 `winner_digest`/时间戳/苛化率、候选数与 `evidence_json`（全体候选的物理界判定、稳健 Z、特征漂移、评分与选择依据）。
- `quarantined_vats`：记录被 `kiln_guard` 隔离的异常槽位、原因代码与残差 Z 分数。
- `ledger_audit_events`：记录规则切换、提交冲突、迟到分片回滚、`SAMPLE_DEDUP_ADJUDICATED` 去重裁定与 `BATCH_PAYLOAD_CHANGED_REJECTED` 换料拒收事件。
- 旧版数据库打开时自动迁移：为 `batch_idempotency_log` 补 `response_json` 列并创建 `sample_dedup_decisions`。

## 2. 数值与状态不变量

1. **五态等价**：单条（`micro_batch_size=1`）、微批（`micro_batch_size=3`）、整批（`micro_batch_size=N`）、记录/分片乱序、掺入任意填充槽五种执行路径，产出的最终权重、偏置、样本均值与方差最大绝对误差 `< 1e-12`。
2. **极端数值稳健**：输入特征叠加 `1e9` 大偏移或处于 `1e120` / `1e-120` 极端量纲时，不产生 `NaN` / `Inf`，且二阶矩与梯度保持精度稳定；零方差特征自动归零输出而不除零。
3. **时间窗边界**：`sampled_ts > window_end_ts` 的未来记录被拒收；`sampled_ts < window_start_ts` 的迟到记录单独计数不混入主窗。
4. **版本代次与幂等**：切换 `rule_version` 自动清零旧梯度缓冲；相同 `batch_id` 且 `payload_digest` 一致的重复提交不二次更新权重并回放同一回执；并发提交携带过期 `expected_revision` 返回冲突错误并完整回滚事务。
5. **换料拒收**：同一 `batch_id` 再次上报但规范指纹不同（同批换料/载荷变更）时，拒绝提交并抛出 `BatchPayloadChangedError`（HTTP `409 batch_payload_changed`），同时写入 `BATCH_PAYLOAD_CHANGED_REJECTED` 审计事件；被拒收的变更不会覆盖原回执，随后的原样重试仍返回首次回执。
6. **同号采样单次训练与复测裁定**：同一批次内相同 `sample_uid` 至多保留一条进入训练。内容完全一致的重传按 `EXACT_DUPLICATE` 折叠；读数冲突时由 `SampleDedupAdjudicator` 依据物理区间、批次苛化率中位数/MAD 稳健共识、版本化特征漂移评分裁定，质量接近时优先较新 `sampled_ts` 的复测（`CONFLICT_RETEST_PREFERRED`），否则取稳健评分最优者（`CONFLICT_ROBUST_CONSENSUS`）。裁定与全部候选依据落入 `sample_dedup_decisions` 并在 align 响应 `dedup_decisions` 与 `/ledger` 的 `dedup_decisions` 中返回；裁定不依赖输入顺序或线程。
7. **极小量程有效读数**：端到端管线与对账路径使用 `min_std_eps=1e-300` 的缩放边界，合法的极小量纲尺度（如 `1e-120` 量级传感器）不再被零方差钳制；归约梯度在 `1e12` 定点整数之外保留 42 位精度 Decimal 梯度和，低于定点量子的有效读数仍进入梯度与权重更新，全程不产生 `NaN`/`Inf`。
8. **并发与资源预算**：管线以可重入提交锁串行化“读取状态→计算→原子提交”临界区，`VatLedgerStore` 以独立 RLock 串行化单一 SQLite 连接的全部访问，跨进程由 WAL + `BEGIN IMMEDIATE` + `busy_timeout` 兜底；并发上报不得出现事务交错错误、重复检查点或回执丢失。算法保持 O(N)、不按请求缓存全量历史，并发时延与 tracemalloc 内存峰值不得显著高于初始快照版本（基准 `bench --items 2000 --batches 10` 约 8k items/s、p95≈25ms、峰值≈240KB）。

## 3. HTTP API 契约

| 方法与路径 | 说明 |
|---|---|
| `GET /healthz` | 健康检查，返回当前活跃规则版本与最新修订号 |
| `GET /routes` | 列出所有可用 HTTP 路由 |
| `POST /api/v1/caustify/align` | 提交微批采样执行端到端对齐、守护裁决与检查点落库 |
| `POST /api/v1/caustify/reconcile` | 执行五态等价对拍与批前批后苛化率对账 |
| `GET /api/v1/caustify/ledger` | 查询最新检查点、隔离槽位与审计事件 |
| `POST /api/v1/caustify/revisions` | 注册并激活新苛化规则版本，或执行指定批次撤回回滚 |

`POST /api/v1/caustify/align` 的响应在原有 `batch_id`/`idempotent_replay`/`checkpoint`/`summary`/`verdicts` 之外增加：

- `summary.sample_dedup`（同 `dedup`）：`repeated_uid_groups`、`exact_duplicate_groups`、`conflict_groups`、`duplicate_rows_suppressed`、`raw_in_window_total`、`unique_samples_trained`。
- `dedup_decisions`：每个重复采样号的裁定结果与完整证据（见 1.2）。

错误码约定：`409 revision_conflict`（乐观锁版本过期，事务回滚）、`409 batch_payload_changed`（同 `batch_id` 载荷指纹变更即换料，拒收并留审计）、`404 rule_not_found`、`400 invalid_request`/`invalid_json`。`GET /api/v1/caustify/ledger` 响应新增 `dedup_decisions`（别名 `sample_dedup_decisions`）。
