> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 包机货运航线推荐履约率校准与曝光偏置纠偏 (`charter_route_calib`)

面向跨境包机货运航线推荐场景的在线统计校准与排序裁决服务。系统接收包机推荐曝光日志与准点签收反馈流，完成多时区与异构计量单位归整、推荐位次曝光偏置纠偏、冷启航线收缩估计、准点履约概率校准与分布外拒判、航季滑窗分布漂移监测，并通过 SQLite WAL 持久化策略版本与幂等排序台账。

全部运行与测试仅依赖 Python 3.11 标准库，无需额外第三方依赖包，兼容 `linux/arm64` 与 `linux/amd64` 运行环境。

## 目录结构

- `config/defaults.json`：默认航季策略版本、曝光倾向曲线、校准与漂移阈值配置。
- `docs/DESIGN.md`：子包边界、有向依赖关系、版本传播与状态隔离设计说明。
- `docs/SPEC.md`：数据结构、缺失状态、CLI 参数与 HTTP 接口契约规范。
- `src/charter_route_calib/`：核心业务包
  - `charter_policy_sqlite/`：SQLite WAL 策略版本、乐观锁回滚、基线隔离与推荐裁决幂等台账。
  - `airroute_event_intake/`：包机推荐曝光与迟到签收反馈流接入、时区归整、单位换算与缺失三态识别。
  - `fulfillment_moments_agg/`：单趟流式履约率与延误分布一阶/二阶矩累计、分块并行合并与大基线防抵消统计。
  - `lane_scale_normalizer/`：跨航距/载重/停留时长等货代特征的尺度与平移不变归一化与零方差保护。
  - `exposure_ipw_debiaser/`：推荐位次曝光选择偏置逆倾向纠偏与稀疏新航线收缩估计。
  - `ontime_prob_calibrator/`：准点履约概率极端对数几率防溢校准与分布外包机拒判。
  - `corridor_drift_monitor/`：航季滑窗准点分布漂移监测、事件时间因果截断与退化桶保护。
  - `carrier_rank_arbiter/`：低履约承运商误推防护与冷启长尾航线探索曝光的平衡裁决。
  - `coordinator.py` / `cli.py` / `http_api.py`：端到端编排器、命令行入口与标准库 HTTP 服务。
- `tests/`：按子包独立组织的 `unittest` 测试套件与 CLI/HTTP 集成测试。

## 快速运行

### 本地运行（Python 3.11）

```bash
# 运行端到端业务演示
PYTHONPATH=src python3 -m charter_route_calib.cli demo

# 运行吞吐、P95 时延与峰值内存基准测试
PYTHONPATH=src python3 -m charter_route_calib.cli bench --items 600

# 运行随机分块等价、极端数值、迟到撤回与版本回滚核验
PYTHONPATH=src python3 -m charter_route_calib.cli fuzz --seed 42 --iterations 40

# 启动 HTTP API 服务（默认端口 8000）
PYTHONPATH=src python3 -m charter_route_calib.cli serve --host 0.0.0.0 --port 8000

# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 容器运行

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18350/healthz
curl -s http://127.0.0.1:18350/routes
docker compose down --remove-orphans
```

## 环境变量

- `DATA_DIR`：SQLite 数据库与运行时文件目录，未设置时默认写入系统临时目录下的 `charter_route_calib` 目录，不修改源码树。
- `CHARTER_CONFIG_PATH`：可选的默认配置 JSON 路径，默认读取 `config/defaults.json`。
