# 接口与数据契约规范

## 1. 核心数据契约

### 1.1 包机推荐曝光与签收反馈记录

| 字段 | 类型 | 说明 |
|---|---|---|
| `event_id` | `str` | 事件唯一标识，支持迟到回执定位与撤回 |
| `corridor_id` | `str` | 跨境航线编码，如 `PVG-FRA`、`SZX-LAX` |
| `carrier_id` | `str` | 承运商编码，如 `AIR-CATHAY-C` |
| `slot_position` | `int` | 推荐展示位次（`>= 1`） |
| `event_time` | `str / float` | 事件真实发生时间（支持 ISO-8601 带时区偏移或 UTC 秒） |
| `arrival_time` | `str / float` | 系统实际收到记录的时间（用于因果截断核验） |
| `event_kind` | `str` | `exposure`（曝光）、`receipt`（履约签收）、`withdrawal`（迟到签收撤回） |
| `on_time` | `bool \| None` | 履约是否准点；仅在 `receipt` 事件中有效 |
| `delay_minutes` | `float \| None` | 实际延误分钟数（可为高基准计费/调度偏移量） |
| `features` | `dict` | 航线与货代特征，可附带计量单位与缺失标记 |

### 1.2 缺失三态编码

所有数值特征在接入阶段统一映射为带状态的度量单元：

- `observed`：有效观测值，已换算至标准单位并参与统计与归一化。
- `missing_not_measured`：字段为空、`None`、`NaN` 或显式标注未采集，不参与均值/方差更新，但在分布外评估中计入缺失占比。
- `sensor_stuck_sentinel`：命中已知终端/报文哨兵码（如 `-999`、`-9999`、`999999`、`SENTINEL` 或连续卡死标记），严格隔离不进入在线统计，并提高异常置信度惩罚。

### 1.3 计量单位标准换算

- 距离统一折算为公里（`km`）：支持 `km`、`nm`（海里，1 nm = 1.852 km）、`mi`（英里，1 mi = 1.609344 km）。
- 载重统一折算为公斤（`kg`）：支持 `kg`、`ton`/`t`（1 ton = 1000 kg）、`lb`（1 lb = 0.45359237 kg）。
- 地面停留时长统一折算为分钟（`min`）：支持 `min`、`hr`/`h`（1 hr = 60 min）、`sec`/`s`（1 sec = 1/60 min）。

## 2. 策略版本与台账契约

- `policy_version`：严格递增整数版本号，写入 SQLite WAL 数据库 `charter_calib.sqlite3`。
- 乐观锁规则：发布新策略或执行版本回滚必须携带 `expected_version`；若与当前活跃版本不一致，抛出 `PolicyConflictError` 并拒绝写入（HTTP 返回 `409 Conflict`）。
- 漂移基线隔离：每个 `policy_version` 拥有独立的航线漂移基线命名空间，换版或回滚后自动切换基线，绝不将旧版统计混入新版检测。
- 裁决幂等键：推荐排序快照以 `(decision_key, policy_version)` 唯一索引，重复提交相同请求直接返回已落盘快照并标记 `replayed=true`。

## 3. CLI 子命令契约

所有子命令支持 `--data-dir <PATH>` 与 `--config <PATH>`，执行成功时输出结构化 JSON（包含 `"ok": true`）并以退出码 `0` 结束：

- `python3 -m charter_route_calib.cli demo [--data-dir PATH]`
  运行完整航线接入、纠偏、校准、漂移检测、版本切换回滚与排序裁决示例，输出各阶段摘要。
- `python3 -m charter_route_calib.cli bench [--items 600] [--data-dir PATH]`
  在指定样本规模下实测流式接入与排序吞吐（items/s）、P95 延迟（ms）以及 `tracemalloc` 峰值内存（KiB）。
- `python3 -m charter_route_calib.cli fuzz [--seed 42] [--iterations 40] [--data-dir PATH]`
  执行随机分块切分等价、线性尺度平移不变性、极端对数几率与分布外拒判、退化漂移窗口与迟到撤回、并发版本冲突与回滚核验，输出各项校验结果与隔离统计。
- `python3 -m charter_route_calib.cli serve [--host 0.0.0.0] [--port 8000] [--data-dir PATH]`
  启动多线程 HTTP 服务。

## 4. HTTP API 契约

| 方法与路径 | 说明 |
|---|---|
| `GET /healthz` | 返回服务健康状态、活跃策略版本号与数据库路径状态 |
| `GET /routes` | 返回全部已注册 HTTP 路由清单与方法列表 |
| `POST /api/v1/events/ingest` | 批量接入包机曝光、准点签收或迟到签收撤回事件 |
| `POST /api/v1/rank/evaluate` | 对候选包机航线执行归一化、曝光纠偏、概率校准、分布外检测与排序裁决并落盘 |
| `GET /api/v1/decisions/<decision_key>` | 按幂等键查询当前或指定版本下已落盘的推荐裁决快照 |
| `GET /api/v1/policies/active` | 查询当前生效的策略配置与版本号 |
| `POST /api/v1/policies/publish` | 携带 `expected_version` 发布新航季策略版本，同步刷新下游绑定态 |
| `POST /api/v1/policies/rollback` | 携带 `expected_version` 与 `target_version` 回滚策略版本并隔离旧版漂移基线 |
| `GET /api/v1/drift/status` | 查询指定或全部航线在当前事件时间窗口下的履约漂移分级与退化状态 |
