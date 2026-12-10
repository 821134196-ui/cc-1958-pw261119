# 设计说明：多孔电极端口电流拆分平台

## 1. 目标与约束

| 指标 | 要求 | 实测（200,000 控制体） |
|------|------|------------------------|
| 状态内存 | ≤ 600 MiB | 引擎常驻 **9.16 MiB**（3 个状态数组 4.58 MiB + 工作数组） |
| 短周期请求 p99 | < 170 ms | **~43–58 ms**（均值 ~30 ms，numpy 向量化，循环消减求解器） |
| 副本切换计数 | 循环计数、历史电量不回退 | epoch/seq fencing + int64 纳库仑定点计数 |

设计语言：Python 3.11 + numpy，无原生编译依赖，全部数组运算向量化。

## 2. 物理模型

对每个有限控制体（CV）求解均质化多孔电极方程，三个状态变量：

- `eta` — 双电层过电位 [V]
- `theta_s` — 固相表面嵌锂度 [-]，限制在 `(theta_eps, 1-theta_eps)`
- `c_e` — 电解质盐浓度 [mol/m³]

控制方程（体积量；约定 **j_f > 0 为嵌锂**：Li+ 进入固相、theta 上升、
电解质盐被消耗）：

```
Cdl_vol * d eta/dt   = j_app - j_f                     （双电层）
c_s_max * d theta/dt = +j_f / F                        （固相储能）
d c_e/dt             = D_e ∇²c_e - (1-t+) j_f / F      （电解质）
```

对称 Butler–Volmer 动力学：

```
j_f = 2 j0 sinh(F eta / 2RT)
j0  = F k0 sqrt( c_e · c_s_max·theta · c_s_max·(1-theta) )
```

### 2.1 端口电流拆分

由电荷守恒恒等式 `j_app = j_f + j_c`，双电层电容电流直接得到：

```
j_c = Cdl_vol · d eta/dt = j_app - j_f
```

每个请求返回端口、法拉第、电容三路电流（安培）与积分电量（纳库仑），
以及 `faradaic_fraction` / `capacitive_fraction`，供充电策略选型。

物理行为（见 `benchmarks/demo_split.py`）：
- 恒流充电起始为电容前沿（f_c≈100%），随过电位建立平滑过渡到法拉第主导
  （60 s 时 f_f≈92%）。
- 开路时端口电流恒为零，双电层储能经法拉第路径释放，两路拆分电流严格对冲。

## 3. 数值方法

| 子系统 | 方法 | 稳定性处理 |
|--------|------|-----------|
| 双电层 eta | 显式 Euler | 受 RC 时间常数 `Cdl/(j0 F/RT)` 限制 |
| 固相 theta | 显式 Euler | 受单步 theta 变化量限制（防跨过耗尽夹） |
| 电解质 c_e | 隐式有限体积 + 零通量 Neumann | 无条件稳定，盐总量严格守恒 |
| 三对角求解 | 向量化循环消减（CR），O(n log n) | 对照稠密解/串行 Thomas，误差 < 5e-13 |

### 3.1 循环消减求解器

隐式扩散每请求产生一个常系数三对角系统。20 万行规模下，串行 Thomas
含 Python 循环约需数十至上百毫秒；`solver.py` 的循环消减完全用 numpy
分片向量化（约 18 个 log 层级），实测 p99 约 15–25 ms。前向消减保存偶数
行快照，回代从终端 1–2 行恢复全部未知量；层级间显式追踪全局步长 `s`
与起始偏移 `g_start`，每轮重新分配数组避免视图别名。

### 3.2 脉冲边沿对齐

`Waveform.clipped_step` 保证任何子步都不会跨越分段边界：请求的 dt 被裁剪
到最近边沿，使方波换向、脉冲起止时刻的积分精确落在边沿上，而非被一个
dt 抹平。

## 4. 边界条件覆盖

| 边界 | 处理方式 | 测试 |
|------|----------|------|
| 开路（j_app=0） | eta 经 RC 弛豫，端口电量不变，拆分电流对冲 | `TestOpenCircuit` |
| 方波换向 | 边沿对齐步进 + 迟滞循环计数 | `TestPulseEdges` |
| 反应速率为零（k0=0） | j0/jf 恒零，纯电容，法拉第电量恒为零 | `TestZeroReaction` |
| 极化/浓度耗尽 | j0 浓度门控 + theta 单向门控 + 截止过电位限流 | `TestConcentrationDepletion` |
| 时间步在脉冲边沿起止 | `clipped_step` 精确裁剪，终端时间精确 | `test_step_ending_and_starting_on_edge` |
| 单控制体（n=1） | 唯一 CV 同时是两个 Neumann 边界，矩阵行为恒等行，零通量下盐严格不流失 | `TestSingleControlVolume` |
| NaN/Inf 非法输入 | 波形构造与 `advance` 入口即拒绝，状态被污染前抛错 | `TestFiniteInputGuard` |

### 4.1 耗尽稳定性（关键设计）

持续极化到固相库存耗尽时，若不加约束会出现数值爆炸：theta 被夹到边界后
无法继续吸收固相源，而 BV 电流仍在过电位驱动下产生，导致电解质源符号
反转、浓度指数发散。三层防护：

1. **交换电流浓度门控**：j0 含 `sqrt(theta(1-theta)·c_e)`，反应物耗尽时
   反应速率自然趋零。
2. **步进前单向门控**：用子步前的 theta 判断，达到上/下夹的 CV 禁止对应
   方向的 j_f（无空位不能嵌锂、无锂不能脱锂）。
3. **截止过电位限流**：`eta_cutoff` 类比电池上下截止电压，达到后该方向
   施加电流被裁剪到反应可承载值，eta 被强制有界，杜绝双电层无限储能。

## 5. 持久化与副本切换

### 5.1 不回退的计数

- 三路电量用 **int64 纳库仑定点**累加（`to_nanocoulombs` 四舍五入到整数），
  不使用浮点求和，从根本上消除舍入漂移。
- **整数守恒恒等**：端口电量与法拉第电量各自舍入到纳库仑网格，电容电量由
  整数减法 `q_c = q_port - q_f` **派生**，而非独立舍入。独立舍入会在约 25%
  的请求上使三路整数电量相差 1 nC；派生写法保证每个请求与累计值都严格满足
  `q_port == q_f + q_c`（见 `test_integer_charge_identity_exact_over_many_requests`）。
- 循环计数（半循环/全循环）与电流方向符号一并持久化。
- 检查点为单文件 JSON 信封：状态数组 gzip+base64 编码，整体 CRC32 校验，
  临时文件 `os.replace` 原子替换 + 目录 fsync，杜绝读到撕裂文件。20 万 CV 的
  检查点压缩后约 0.09 MiB（均匀场压缩率高），单次提交 ~33 ms、加载 ~4 ms，
  与一次计算请求同量级。
- `Engine.restore` 在加载时即拒绝非有限状态（NaN/Inf）和违反电量恒等的快照，
  避免损坏数据延迟到数值运算或整数转换才暴露。

### 5.2 Epoch/Sequence fencing

```
Fence = (epoch, seq)   # 字典序比较
```

- 主副本在某 epoch 内递增 seq 提交。
- 备副本提升时开启严格更大的新 epoch（默认 highest.epoch+1），seq 归零，
  物理计数从检查点完整继承。
- 每次 `commit` 都在一把**独占文件锁**（`fcntl.flock`）内重读磁盘上的 fence
  并完成原子替换：被网络分区的旧主即使内存视图滞后，其陈旧 (epoch, seq)
  提交也会被拒绝（脑裂防护）；同机多写者也无法在"读 fence—替换"之间插入
  竞争写入（消除 TOCTOU 窗口）。并发提交同一 fence 时恰好一个成功
  （见 `test_concurrent_writers_are_serialized_by_fence`）。
- 校验失败（CRC 不符、截断、格式未知）抛 `CheckpointError`，服务拒绝
  在损坏状态上启动而非静默重置。
- **请求级原子性**：`CellEvaluationService.evaluate` 在推进前快照引擎；若
  随后的持久化提交被 fence 拒绝，引擎状态、时间与计数立即回滚到请求前，
  错误再向上抛出。因此调用方重试只会把同一区间执行一次，不会因"内存已
  推进、磁盘未提交"而重复计入物理量（见
  `test_failed_commit_rolls_back_engine_so_retry_does_not_double_count`）。
- 并发契约：同一时刻逻辑上只有一个主副本可写；文件锁覆盖同机进程，跨机
  共享存储的强一致需由底层文件系统（如带锁的网络盘）或外部协调服务保证。

## 6. 目录结构

```
src/porous_electrode/
  parameters.py   物理参数与初始状态
  waveform.py     分段恒流波形与边沿裁剪
  solver.py       三对角循环消减 + Thomas 参考实现
  engine.py       动力学、时间推进、电流拆分、整数电量、循环计数
  checkpoint.py   原子检查点、CRC32、fencing
  service.py      请求 API、副本提升、状态查询
tests/            unittest 功能 + SLO 套件（SLOW=1 跑满 20 万规模）
benchmarks/       bench_scale（SLO 实测）、demo_split（物理行为演示）
```

## 7. 取舍与扩展

- 当前固相采用均匀单粒子近似（SPM 风格），未引入固相径向扩散；电解质为
  一维有限体积。若需完整 P2D，可在 `engine.py` 增加固相径向网格，求解器
  与持久化层无需改动。
- 显式 RC 子步在普通工况下每请求仅 1–2 步；极端动力学下由 `max_substeps`
  兜底并对超horizon报错，而非静默失真。
- 检查点默认每请求提交；对延迟极敏感的路径可 `evaluate(commit=False)` 后
  批量提交，fencing 语义不变。
