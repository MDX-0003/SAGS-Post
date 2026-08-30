---
name: performer-geometry-missing-degraded-retention
description: 0819-154424 帧保留率塌缩到 0.03% 的根因——LiteGS 未重建出演演员，"人"由 σ 167~745m 的巨型高斯画成假象，SAGS 种子锚不上
metadata:
  type: diagnosis
  date: 2026-08-30
  frame: 0819-154424 (sub_dir 0819)
  conclusion: 输入数据问题（上游 LiteGS），非 SAGS 代码 bug；重跑/换机均无效
---

## 诊断：演员几何缺失 → 种子锚偏 → 投票断流 → 保留 0.03%

**症状**：host 跑 `0819-154424`，`status: ok` 但 retained 95/295,552（0.03%；健康帧
154623 为 35.5%）。`confidence_summary.json` 的 actor_audit 里 12 视图中 **8 个
`too_few_visible_seed_points`**（种子投影为 0），仅 4 个视图产出票数
11,654 / 33 / 2 / 0。`adaptive_actor_seed_thresholds` 塌缩到 0.04（健康帧 0.14~0.22）。

**证据链**（全部实测，详见 2026-08-30 会话审计脚本）：

1. **80 个种子全部飘在背景**：bbox z∈[3.47,7.49]、y∈[-4.7,-1.7]（台后结构+台下地板）。
   8/12 相机里投影为 0（相机背后或出画）。两个 actor 共享 21 个种子（参考 DINO 框嵌套）。
2. **DINO 看到的"人"在舞台中央**（世界 ≈ (0,-0.5,0.9)，渲染深度 1.7，mask 内 alpha 0.97），
   但该区域 49,349 个雾团高斯（opacity 均值 0.03）**中心投影无一落在 mask 内**——
   参考 mask（17,037 px）内只有 **261 个高斯中心**，全在 z 3~8 背景。
3. **"人"是巨型高斯画的**：盖住人体中心像素 (413,422) 的 595 个 splat 中 415 个 σ>0.3m；
   不透明度加权深度 1.50 ≈ 渲染值 1.74。主力：#103301（σ=745m, op=0.012, 位于舞台正中，
   像素半径 55 万 px）、#75253（σ=167m）。巨型高斯中心投影在 mask **外**。
4. **尺度错配导致锚不上**：`gaussian_mask_coverage`（renderer.py:236）只在中心
   ±clip(radius,1,18)px 采样——千公里级 splat vs 18px 采样窗，画"人"的巨型高斯
   coverage≈0，永远进不了种子。
5. **种子退路**：mask 内 261 个背景高斯靠 soft 模式深度权重下限 0.12（renderer.py:287，
   "防止部分遮挡抹掉肢体"）拿到 floor 分，实测种子 coverage 中位数恰好 0.120，
   越过 `actor_seed_min_coverage=0.1` 入选 → 种子整体锚偏。
6. **健康帧对照（worker4, 154623）**：同样有 6,118 个巨型高斯（最大 σ=3,966m——巨型高斯
   本身不是区分因素！）；但其 DINO 框是 80×228 站立人形（坏帧为 334×171 宽扁团），
   参考 mask 内 **4,780 个高斯中心**（中位 z 1.8 ≈ 渲染深度 2.5，深度一致），
   种子 12/12 视图可见，单视图投票 1.2 万~3.3 万。

**因果链**：

```
演员在移动（运动模糊 → COLMAP 无法三角化）
→ LiteGS 未重建演员几何，用 2~3 个巨型高斯糊在舞台中央
→ RGB 渲染仍有人形（alpha 0.97），DINO/SAM 照常检出 → status ok（流水线"正常"走完）
→ 巨型高斯中心在 mask 外 + 采样窗 18px → coverage≈0，锚不上
→ 种子退而锚到 mask 内背景高斯 → 8/12 视图种子不可见 → 投票断流 → 保留 0.03%
```

**判断要点**（复用）：
- `status: ok` + 保留率骤降 + 过半视图 `too_few_visible_seed_points` ⟹ 先怀疑
  **种子锚偏**，再看种子 bbox 是否与 DINO 检出区域（反投影 mask 渲染深度中位）重叠。
- mask 内高斯中心计数（健康 4,780 vs 坏帧 261）是快速判别指标。
- `voted_gaussians: 0` 在 view_results 里是初始检测阶段占位符（pipeline.py:297 写死 0），
  真正的逐视图投票审计在 confidence_summary.json 的 actor_audit——别被它误导。

**遗留建议**（均未实施）：
- report.json 加 sanity 警告：种子深度中位数 vs 参考 mask 渲染深度中位数偏差 >1m、
  或被拒视图过半 → 标记 `performer_geometry_missing`，让 daemon 能区分
  "分割失败"与"源数据没重建出人"。
- 输入预处理可过滤 σ>0.3m 巨型高斯（本帧 5,406 个）作卫生措施——但救不了本帧
  （演员仍然没有几何），根本解法在 LiteGS 侧（动态物体/运动模糊处理）或跳过此类帧。
- 健康帧保留 35.5% 偏高，其 mask 质量值得单独复审一次。
