# 多孔电极端口电流拆分平台

将多孔电极端口电流拆分为**双电层电容储能**与**法拉第反应**两路，面向电芯
充电策略选型。支持 20 万有限控制体（CV）规模，满足内存与尾延迟 SLO，并提供
副本切换下计数不回退的持久化保证。

## 快速开始

```bash
pip install -r requirements.txt
# 功能测试（小规模，秒级）
PYTHONPATH=src python -m unittest discover -s tests
# 规模 SLO 测试（20 万 CV）
SLOW=1 PYTHONPATH=src python -m unittest tests.test_slo
# 性能基准与物理演示
PYTHONPATH=src python -m benchmarks.bench_scale
PYTHONPATH=src python -m benchmarks.demo_split
```

## 最小用法

```python
from porous_electrode.parameters import ElectrodeParams
from porous_electrode.engine import Engine
from porous_electrode.waveform import square_wave

params = ElectrodeParams(n_cv=200_000)
engine = Engine(params)
wave = square_wave(period=4.0, amplitude=80.0, n_cycles=10)

report = engine.advance(wave, horizon=0.05)   # 一个短周期请求
print(report.i_faradaic, report.i_capacitive) # 端口电流拆分 [A]
print(report.faradaic_fraction)               # 法拉第占比 [-]
print(engine.q_faradaic_nc, engine.full_cycles)  # 持久计数
```

带检查点与副本切换的服务式用法：

```python
from porous_electrode.checkpoint import CheckpointStore
from porous_electrode.service import CellEvaluationService

store = CheckpointStore("/var/lib/cell/cp.json")
svc = CellEvaluationService(params, store, epoch=1)
svc.evaluate(wave, horizon=0.05)              # 每次请求原子提交
# ... 故障转移到备副本 ...
standby = CellEvaluationService(params, CheckpointStore("/var/lib/cell/cp.json"))
standby.promote_replica()                     # 新 epoch，计数完整继承
```

## 满足的需求

| 需求 | 实现 |
|------|------|
| 双电层/法拉第拆分 | `j_app = j_f + j_c` 守恒恒等式，Butler–Volmer 求 j_f |
| 20 万 CV 内存 ≤ 600 MiB | 实测引擎常驻 9.16 MiB |
| 短请求 p99 < 170 ms | 实测 ~37–58 ms（向量化循环消减） |
| 副本切换计数不回退 | int64 纳库仑定点 + epoch/seq fencing + CRC32 原子检查点 |
| 开路/方波/零反应/耗尽/边沿 | 五类边界均有专门处理与回归测试，见 `docs/DESIGN.md` |

## 文档

- [设计说明](docs/DESIGN.md)：物理模型、数值方法、耗尽稳定性、fencing 协议
- `tests/`：42 个功能测试 + 3 个规模 SLO 测试
- `benchmarks/`：SLO 基准与端到端物理行为演示
