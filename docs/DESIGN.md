# caustify_align 架构设计

## 1. 业务背景与系统目标

`caustify_align` 面向造纸制浆厂碱回收工段（黑液燃烧、绿液澄清与石灰苛化槽群），解决多工段在线采样在单条、微批、整批、分片乱序及填充槽等不同执行路径下的数值漂移问题，确保苛化率回归模型的特征缩放、分片归约与权重更新满足严格数值一致与状态可追溯。

## 2. 模块边界与依赖拓扑

系统采用纯 Python 3.11 标准库实现，按无环依赖图（DAG）划分为 7 个物理独立子包：

```
vat_ledger (M6)
   └─> liquor_ingest (M1)
         └─> lime_scale (M2)
               └─> slaker_reduce (M3)
                     └─> caustic_accum (M4)
                           └─> kiln_guard (M5)
                                 └─> alkali_reconcile (M7)
```

- `vat_ledger`：基于 SQLite WAL 持久化苛化规则版本、检查点快照、幂等提交回执、异常槽位隔离记录与回滚审计日志，不依赖其他业务模块。
- `liquor_ingest`：执行时间窗 `[window_start_ts, window_end_ts]` 边界裁剪、未来采样拦截、填充槽掩码标记及规范键排序微批切分。
- `lime_scale`：按 `vat_ledger` 中的版本配置缩放总滴定碱（TTA）、生石灰配比、消化温度与绿泥固含量，处理缺失哨兵、零方差特征与极端量纲。
- `slaker_reduce`：采用高精度定点十进制整数化按规范键排序累加，并基于锚点平移二阶矩合并各苛化槽统计量，消除浮点结合律差异与大偏移相消误差。
- `caustic_accum`：维护绑定规则代次的微批梯度累积缓冲，版本切换时强制清空旧代次缓冲，按总有效样本数归一步进并执行 L2 范数裁剪。
- `kiln_guard`：区分石灰窑传感器突变异常分片（降权/隔离写入账本）与冬季高固含量长尾正常工况（保留样本权重并标注长尾状态）。
- `alkali_reconcile`：提供批前批后苛化率残差对账、五态等价对拍（单条/微批/整批/乱序/填充）、极端偏移与回滚重放验证以及线性复杂度吞吐基准。

## 3. 版本与检查点状态传播

1. 每次批对齐请求先从 `vat_ledger` 读取当前活跃规则版本（`rule_version`）与最新检查点（`state_revision`）。
2. `liquor_ingest` 将 `rule_version` 写入批次信封；`lime_scale` 与 `slaker_reduce` 校验版本一致后执行缩放与定点归约。
3. `caustic_accum` 校验累积器内缓存代次是否等于当前 `rule_version`，不匹配则触发代次重置并记录切换事件。
4. `kiln_guard` 将判定为隔离的异常槽位提交给 `vat_ledger` 落库，随后通过乐观锁原子写入新检查点与幂等回执。
5. 迟到分片撤回通过 `vat_ledger` 回滚至父检查点并重新计算，保证账本与模型权重严格对齐。

## 4. 二期演进边界

- **分布式多窑区并行归约接口**：`slaker_reduce` 的分片汇总契约 `ShardFixedPointSummary` 已支持可结合合并，后续可直接接入多机 RPC 聚合而无需改动上游缩放与下游累积逻辑。
- **在线特征漂移监控插件**：`lime_scale` 输出的 `FeatureScaleAudit` 预留了缺失率与极端值计数，后续可挂载自适应版本发布审批流。
- **多目标联立回归扩展**：`caustic_accum` 与 `vat_ledger` 以向量列表存储模型权重，后续可扩展为同时预测苛化率与白液残碱的矩阵参数表。
