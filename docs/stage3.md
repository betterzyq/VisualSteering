# 阶段 3 验收记录

运行目录 ID 为 `stage3-cpu`。CPU 测试来自干净代码提交 `951f8ee5b1a4291fb81999838fd5b6e1ee338c8c`，环境为 Python `3.10.8` 与 PyTorch `2.1.2+cu121`。完整运行信息、诊断和测试日志保存在运行目录的 `run.json` 和 `tests.log`。

## 接口和容差

`scripts/visual_solver.py` 中的 `solve_visual_protection(h, w, theta, U, epsilon_v, rho)` 返回原设备上的 FP64 `delta` 和 `CorrectionDiagnostics`。`h`、`w` 是同长向量，`U` 是按列给出的证据基。`w` 与 `theta` 使用同一仿射分数尺度，实验调用使用阶段 2 的单位方向。`epsilon_v` 和 `rho` 都是激活空间的绝对 L2 长度。`epsilon_v=0` 为严格保护，`epsilon_v=math.inf` 走无保护参考解，`rho` 为有限非负数。

求解器通过 `U @ (U.T @ w)` 分解证据方向。基的最大 Gram 矩阵误差超过 `1e-5` 时拒绝输入，在该容差内且误差大于 `1e-12` 时用薄 QR 恢复同一子空间的正交基。方向范数至多 `1e-12` 时返回 `invalid_direction`。平行或正交补分量范数至多 `1e-12‖w‖₂` 时走相应的退化分支。步长与边界复核使用 FP64 相对数值容差 `1e-12`，零总预算精确要求零改动。低秩投影形式参考 GSCSteer 的 `project_vector_field`，本求解器为独立实现。[GSCSteer 固定源码](https://github.com/betterzyq/manifold_odesteer/blob/8cdadbee5c4ca186925cab63b19f80ce8f7d5924/src/odesteer/steer/_manifold.py)

有效方向且 `B_before≥0` 时返回 `safe`。触发后计算满足边界和投影预算的最小范数修正。预算内的有效修正返回 `applied`。视觉约束阻断解时为 `visual_unreachable`，最小修正超过总预算时为 `total_unreachable`，非有限候选或数值复核失败时为 `numerical_failure`。失败返回零改动。总预算不可达时仍返回所需范数，视觉约束下无解时所需范数为 `None`。诊断保存原始分数、修正后分数、缺口、所需和实际范数、视觉投影变化以及方向分解范数。

## CPU 测试和低精度回写

**20 项测试全部通过。** 使用种子 731 生成 48 个随机正交基问题，对照 8,193 点有符号一维网格的最小范数，并检查边界、总位移、证据投影和收紧预算后的拒绝。手算例覆盖严格保护、软预算饱和及未饱和、无保护、空基、全秩基、退化方向和非法输入。

以下是同一严格保护例的实测值。`h=(1,1)`，`w=(1,0)`，`theta=1.0025`，证据基为 `(1,1)/√2`，视觉预算为 0，总预算为 `0.0036`。FP64 修正约为 `(+0.0025, −0.0025)`。

| 检查对象 | `B_after` | 实际位移范数 | 视觉投影变化 | 边界 / 总预算 / 视觉预算 |
| --- | ---: | ---: | ---: | --- |
| FP64 求解候选 | `−4.34×10⁻¹⁹` | `0.00353553` | `7.11×10⁻²¹` | 通过 / 通过 / 通过 |
| FP16 回写 `(1.0029296875, 0.99755859375)` | `+0.00042969` | `0.00381360` | `0.00034527` | 通过 / 失败 / 失败 |
| BF16 回写 `(1.0, 0.99609375)` | `−0.00250000` | `0.00390625` | `0.00276214` | 失败 / 失败 / 失败 |

`audit_writeback` 从回写张量测量实际分数、位移和投影，并给出逐项判定。精确可表示的修正也在两种低精度下通过测试，另测了溢出后明确标记非有限回写。

```python
import math
import torch
from scripts.visual_solver import audit_writeback, solve_visual_protection

h = torch.ones(2, dtype=torch.float16)
w = torch.tensor([1.0, 0.0], dtype=torch.float64)
U = torch.ones((2, 1), dtype=torch.float64) / math.sqrt(2)
delta, plan = solve_visual_protection(h, w, 1.0025, U, 0.0, 0.0036)
written = (h.double() + delta).to(h.dtype)
audit = audit_writeback(h, written, w, 1.0025, U, 0.0, 0.0036)
print(plan, audit)
```

复跑全部测试使用 `python -m unittest discover -s tests -v`。
