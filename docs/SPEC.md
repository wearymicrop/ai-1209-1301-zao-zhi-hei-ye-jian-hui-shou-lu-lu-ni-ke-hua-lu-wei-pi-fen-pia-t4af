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
- `batch_idempotency_log`：以 `batch_id` 为主键，记录首次提交的 `checkpoint_id` 与响应摘要，重复提交直接回放原结果。
- `quarantined_vats`：记录被 `kiln_guard` 隔离的异常槽位、原因代码与残差 Z 分数。
- `ledger_audit_events`：记录规则切换、提交冲突与迟到分片回滚事件。

## 2. 数值与状态不变量

1. **五态等价**：单条（`micro_batch_size=1`）、微批（`micro_batch_size=3`）、整批（`micro_batch_size=N`）、记录/分片乱序、掺入任意填充槽五种执行路径，产出的最终权重、偏置、样本均值与方差最大绝对误差 `< 1e-12`。
2. **极端数值稳健**：输入特征叠加 `1e9` 大偏移或处于 `1e120` / `1e-120` 极端量纲时，不产生 `NaN` / `Inf`，且二阶矩与梯度保持精度稳定；零方差特征自动归零输出而不除零。
3. **时间窗边界**：`sampled_ts > window_end_ts` 的未来记录被拒收；`sampled_ts < window_start_ts` 的迟到记录单独计数不混入主窗。
4. **版本代次与幂等**：切换 `rule_version` 自动清零旧梯度缓冲；相同 `batch_id` 重复提交不二次更新权重；并发提交携带过期 `expected_revision` 返回冲突错误并完整回滚事务。

## 3. HTTP API 契约

| 方法与路径 | 说明 |
|---|---|
| `GET /healthz` | 健康检查，返回当前活跃规则版本与最新修订号 |
| `GET /routes` | 列出所有可用 HTTP 路由 |
| `POST /api/v1/caustify/align` | 提交微批采样执行端到端对齐、守护裁决与检查点落库 |
| `POST /api/v1/caustify/reconcile` | 执行五态等价对拍与批前批后苛化率对账 |
| `GET /api/v1/caustify/ledger` | 查询最新检查点、隔离槽位与审计事件 |
| `POST /api/v1/caustify/revisions` | 注册并激活新苛化规则版本，或执行指定批次撤回回滚 |
