> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# caustify_align — 造纸黑液碱回收炉绿泥苛化率微批分片聚合与数值对齐

纯 Python 3.11 标准库实现的工业过程回归微批数值对齐与状态账本引擎，面向碱回收苛化槽群多工段采样数据，保障单条/微批/整批/乱序/填充五态数值等价、规则版本代次隔离与 SQLite WAL 事务可回滚。

## 快速开始（本机 Python 3.11 直跑）

无需安装任何第三方依赖，直接使用系统 Python 3.11 运行单元测试与 CLI 工具：

```bash
# 1. 运行全部单元测试（unittest 与 pytest 均可在 1 秒内完成）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. 运行端到端演示、吞吐基准与故障重放校验
PYTHONPATH=src python3 -m caustify_align.cli demo
PYTHONPATH=src python3 -m caustify_align.cli bench --items 2000 --batches 10
PYTHONPATH=src python3 -m caustify_align.cli fault-replay

# 3. 启动本地标准库 HTTP API 服务（默认端口 8000）
PYTHONPATH=src python3 -m caustify_align.cli serve --host 127.0.0.1 --port 8000
```

## 模块架构

项目采用严格 DAG 依赖结构的 7 个独立业务子包：

1. `vat_ledger`：SQLite WAL 规则版本表、检查点快照、幂等回执、异常槽隔离与乐观锁回滚。
2. `liquor_ingest`：黑液/绿泥采样时间窗裁剪、填充槽掩码与规范键微批切分。
3. `lime_scale`：版本化特征缩放、缺失哨兵隔离、零方差防除零与极端量纲归一化。
4. `slaker_reduce`：高精度定点十进制排序求和与锚点平移二阶矩确定性归约。
5. `caustic_accum`：版本代次绑定微批梯度累积、L2 范数裁剪与等价步进。
6. `kiln_guard`：异常石灰窑分片降权隔离与高固含量长尾工况保留。
7. `alkali_reconcile`：批前批后苛化率对账、五态等价对拍与 O(N) 性能基准。

## HTTP API 端点

服务内置于 `caustify_align.http_api`，支持以下接口：

- `GET /healthz`：服务健康状态、活跃规则版本与最新修订号。
- `GET /routes`：返回已注册路由清单。
- `POST /api/v1/caustify/align`：执行微批对齐、异常守护与原子检查点提交。
- `POST /api/v1/caustify/reconcile`：执行五态等价对拍与残差对账。
- `GET /api/v1/caustify/ledger`：查询检查点历史、隔离槽位与审计事件。
- `POST /api/v1/caustify/revisions`：注册新规则版本或按 `batch_id` 执行迟到分片撤回回滚。

## 可选容器部署

如需通过容器运行 HTTP 服务（宿主机映射端口 `18510`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18510/healthz
docker compose down --remove-orphans
```
