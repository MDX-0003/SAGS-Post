---
name: seed-pixel-round-before-filter
description: project_gaussian_indices 先过滤后取整导致 mask 索引越界（IndexError: index 540 out of bounds for axis 0 with size 540）
metadata:
  type: bug-fix
  date: 2026-08-30
  fixed_in_worktree: host (DESKTOP-4HGE4VH) + worker4 (DESKTOP-TJAFIK8)，尚未 commit
---

## Bug：种子提示像素先过滤后取整 → mask 索引越界

**症状**（daemon 日志，SAGS 后处理阶段崩溃）：

```
File "stage_human_seg/seed_transfer.py", line 133, in choose_actor_instance_mask
    positive_support = float(mask[points[:, 1], points[:, 0]].mean())
IndexError: index 540 is out of bounds for axis 0 with size 540
```

首次出现：worker4 跑 `0819-154623` 帧（daemon-20260830-175552/worker4.log）。
**强烈误导性**：当时"主机能跑、worker4 不能跑"，看起来像环境问题——实际与机器无关，纯粹是该帧恰好有一个种子高斯投影落在图像最底边（y≈539.6）。主机若跑同一帧同样会崩。判断此类问题先看 traceback，再下"环境"结论。

**根因**：[../../stage_human_seg/renderer.py](../../stage_human_seg/renderer.py) 的 `project_gaussian_indices`（种子高斯 → SAM 提示像素）：

```python
# 旧代码（错误）：先用浮点坐标过滤，再取整
in_frame = ... & (pixels[:, 1] < spec.height)     # 539.6 < 540 → 通过
return np.rint(pixels[in_frame]).astype(np.int32)  # rint(539.6) = 540 → 越界！
```

图像高 540 时合法像素索引是 0~539；浮点 539.6 通过 `< height` 检查，四舍五入后变 540，下游 `mask[points[:,1], points[:,0]]` 直接 IndexError。

同文件姊妹函数 `project_visible_gaussians`（第 ~206 行）一直是**先 `np.rint` 取整、再用整数坐标过滤**（正确写法）——只有给种子提示点用的这个函数顺序写反了，属于"一处修了另一处漏"。

**修复**（2026-08-30，与姊妹函数对齐）：

```python
pixel_ids = np.rint(pixels).astype(np.int32)
in_frame = valid_w & (view_points[:, 2] > 0) & (ndc[:, 2] >= 0.0) & (ndc[:, 2] <= 1.0) \
    & (pixel_ids[:, 0] >= 0) & (pixel_ids[:, 0] < spec.width) \
    & (pixel_ids[:, 1] >= 0) & (pixel_ids[:, 1] < spec.height)
return pixel_ids[in_frame]
```

**验证**：worker4 上用 daemon 原样命令重跑 `0819-154623` → `status: ok`，35.7s，
retained 105,071/296,064（35.5%，健康水平；对比 154424 帧当时的退化结果 0.03%）。

**遗留事项**：
- 修复只存在于主机和 worker4 两个工作区（worker4 是 scp 同步的，非 git pull）。**必须 commit + push**，否则重新 clone 的机器会再踩一次。
- 同一帧检查清单：任何"先比较后取整/先取整后比较"混用的像素边界判断都值得 grep 一遍 `np.rint`。
