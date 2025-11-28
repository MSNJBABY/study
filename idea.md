# # note



**Lightweight Thermal Super-Resolution and Object Detection for Robust
Perception in Adverse Weather Conditions**

> 1. 在恶劣环境下引入红外信息，做信息选择而不是简单融合
>    1. 你的红外/热成像可以在“可见光表现很差”时才介入，
>    2. 甚至可以在 loss 或模块级上做 “degradation-aware gating”。

**设计一个特征增强模块，并结合模态信息有偏向的选择**

1. 清晰条件下RGB很强，热像一般，恶劣条件下Thermal强，RGB图像一般。根据可见光图像的退化程度在两者间切换权重
   1. 先估计rgb图像的退化程度
      1. 高质量：RGB为主+IR为辅
      2.  中度退化：RGB特征增强+IR特征一起用（融合提升鲁棒性） 
      3.  严重退化：**减小 RGB 权重，甚至只用 IR** 或 IR 主导。 
2.  用 IR 作为“教师”，指导 RGB 增强模块在恶劣场景下该关注什么 
3. 这段话的核心启发是：在恶劣环境下，仅靠增强可见光图像/特征并不总是可靠，更关键的是感知到可见光的退化程度，并与热成像进行 **自适应切换或加权融合**。
    增强模块（如 NARB）可以被设计成 **退化感知的特征增强块**：
   - 在清晰场景下，轻量增强可见光特征；
   - 在严重退化时，减弱对可见光的依赖，更多依靠热成像，并通过可学习投影在共同特征空间内完成统一处理与决策。

**退化感知的特征增强模块**

 模块先“感知/估计”当前场景退化程度，然后再决定：
 增强多少、增强哪些通道、RGB 和 IR 各占多少比重。 

* 退化估计子网：用可见光的浅层特征估计退化程度
* 增强分支：
* 退化感知门控融合



**ICAFusion: Iterative cross-attention guided feature fusion for multispectral
object detection**



**SCRDet++: Detecting Small, Cluttered and Rotated Objects via Instance-Level Feature Denoising and Rotation Loss Smoothing**



# 改进方案

 思路总览：在 **DCFM 融合处引入“质量感知 + 可靠性重加权”**，在 **MTA/TPA** 处引入“退化先验/蒸馏”，必要时配**轻量增强**做端到端联训，并在**后处理**上采用“照度感知的跨模态 NMS”。 

![1763473029587](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1763473029587.png)



```
很好的切入点！从“低质量可见光（VIS）”出发改进你以 DMM（Disparity‑guided Multispectral Mamba）为基线的红外‑可见光（IR‑VIS）多模态定向（oriented）目标检测，既有现实价值，也有可发表的创新空间。下面按“研究思路 → 可落地的模型改造 → 数据与训练 → 评测与消融 → 高质量参考文献与代码”的顺序给出一份可直接实施的方案。

0) 你的baseline要点（便于对准改造位点）

DMM 的核心由三部分组成：DCFM（Disparity‑guided Cross‑modal Fusion Mamba）、MTA（Multi‑scale Target‑aware Attention）以及用单模态标签辅助优化的 TPA（Target‑Prior Aware）任务；论文在 DroneVehicle 与 VEDAI 上验证有效，同时强调用 Mamba 降低跨模态建模的复杂度瓶颈（相对 Transformer）。源码基于 MMRotate 提供。
arXiv
+1

1) 为什么从“低质量VIS”切入？

低照度/噪声/模糊会让 VIS 分支“掉链子”，造成极端模态失衡，这正是多模态检测在真实环境中的主要痛点之一。近期综述与方法都指出：需要质量/照度感知的自适应融合，而不是“固定配比”地用 VIS+IR。
ScienceDirect
+2
ScienceDirect
+2

2) 面向“低质量VIS”的 DMM+ 改造（按优先级可逐步实现）

思路总览：在 DCFM 融合处引入“质量感知 + 可靠性重加权”，在 MTA/TPA 处引入“退化先验/蒸馏”，必要时配轻量增强做端到端联训，并在后处理上采用“照度感知的跨模态 NMS”。

2.1 质量感知的 DCFM（Q‑DCFM）

做法：在 VIS 分支头部插入一个退化/照度估计器（Degradation/Illumination Estimator，单层轻量 CNN 或 NR‑IQA 子网），预测 per‑pixel/patch 的 q_vis（亮度/噪声/模糊综合分数）。将 q_vis 映射为 DCFM 中各扫描方向或通道的门控系数，对 Mamba 的状态更新/选择性扫描做调制；并对跨模态融合权重做 soft gating：

𝐹
=
𝛼
(
𝑞
𝑣
𝑖
𝑠
)
⋅
𝐹
𝑉
𝐼
𝑆
+
(
1
−
𝛼
(
𝑞
𝑣
𝑖
𝑠
)
)
⋅
𝐹
𝐼
𝑅
F=α(q
vis
	​

)⋅F
VIS
	​

+(1−α(q
vis
	​

))⋅F
IR
	​


让低质量 VIS 区域更多依赖 IR，反之亦然。

依据：照度/质量引导的 RGB‑T 融合可显著缓解模态失衡（IGT/illumination‑guided 等）；同时有工作专门面向“极端模态失衡”设计了质量感知的模态交互模块。
ScienceDirect
+1

与 DMM 的对接位：替换/包裹 DCFM 的融合算子，不动整体骨干。

2.2 IR→VIS 的“退化感知蒸馏”（D‑KD）

做法：以 IR‑only 教师在“低质量 VIS”样本上产生软标签/特征引导，对 VIS 分支做蒸馏；蒸馏损失按 q_vis 自适应加权（q_vis 越低，蒸馏权重越大）。

动机：当 VIS 极差时，直接强融会引入噪声；让 IR 在“坏 VIS”样本上带路更稳。与 DMM 的 TPA 互补——TPA 用单模态标签增强 MTA 的目标感知，此处进一步在退化场景下稳定 VIS 表征。
arXiv

2.3 轻量、端到端的低照增强（LLIE‑in‑the‑loop）

做法：串联一个可学习的 LLIE 子网（如亮度/对比度自适应的浅层网络），与检测端到端联合训练；损失以检测 mAP 为主导，而非仅追求视觉观感。

依据：端到端“增强→检测”的联合训练比离线增强更有利于检测器（ICPR’20），而最新 LLIE 工作已能做全局‑局部联合亮度调整且轻量。
wuyirui.github.io
+1

注意：保持子网轻量，必要时只在训练开启、推理走旁路（或蒸馏到主干）。

2.4 照度感知的跨模态 NMS（IA‑NMS）

做法：用图像整体/局部照度估计值，在 NMS 阶段对 IR/VIS 候选框置信度做再加权（夜/暗场景提高 IR 权重，亮场景维持 VIS 权重）。

依据/资源：DroneVehicle 官方资料就提出了照度感知的跨模态 NMS思路，可直接复现改造到 DMM pipeline。
GitHub
+1

2.5 更贴合二维结构的 Mamba 变体与 OBB 检测头细化

做法：将 DMM 中视觉 SSM 部分替换/增补为 Spatial‑Mamba/大条带卷积结合的视觉 SSM，以更好处理二维局部‑全局依赖；并在旋转框回归头增加角度不确定性建模或分布式角度回归（提升在弱纹理/低照下的角度稳定性）。

依据：新近视觉 SSM（Spatial‑Mamba、LS‑MambaNet、Mamba‑YOLO 等）在检测上提供了更高效的长程建模；面向遥感定向检测亦出现了 OriMamba/RemoteDet‑Mamba 等专向改造。
arXiv
+4
arXiv
+4
MDPI
+4

2.6 早期融合的高效化备选（边缘部署友好）

做法：在保持 DMM 双分支的前提下，于输入端加入学习到的“波段选择/通道混合”，以提升 early‑fusion 的下限，兼顾速度与精度。

依据：近期工作系统性重审了 RGB‑T 早期融合并给出改良策略（效率友好）。
arXiv

实现落点小结

模型：Q‑DCFM（融合层门控）＋ D‑KD（蒸馏）＋（可选）LLIE 子网。

后处理：IA‑NMS。

骨干：可逐步尝试 Spatial‑/LS‑/OriMamba 等替换块。

3) 数据、增强与训练策略（面向“低质量VIS”）
3.1 数据集与场景覆盖

DroneVehicle（RGB/IR 对、含 OBB）：与 DMM 完全契合；你可以按亮度阈值划分 day/night 子集做分层评测。
GitHub
+1

VEDAI（多光谱、航空车辆）：虽非成对 IR‑VIS，但具多光谱与多朝向/阴影变化，可作补充域提升。
downloads.greyc.fr

其他无人机/夜间资料多为单模态或非 OBB（如 VTUAV/FLIR/KAIST、ExDark 等），可用于预训练/自监督或做夜景风格迁移支撑，但需注意域差异。
arXiv
+1

3.2 有针对性的退化增强（建议作为标准训练管线）

光照：随机 gamma/曝光、亮度曲线分段拉伸（模拟非均匀照明）。

噪声：成像噪声（shot/read 混合）、JPEG 压缩伪影。

模糊/抖动：运动模糊核库 + 随机角度（贴合 OBB 角度敏感性）。

IR‑VIS 同步增强：仅对 VIS 施加低照/噪声退化，IR 仅做轻微扰动→制造可控模态失衡，驱动 Q‑DCFM 学到正确门控。

3.3 训练细节建议

采样与损失加权：对“低照样本”过采样；总损失中加入 
𝜆
𝑏
𝑎
𝑑
⋅
𝐿
𝐾
𝐷
λ
bad
	​

⋅L
KD
	​

 与 
𝜆
𝑞
⋅
𝐿
𝑞
𝑢
𝑎
𝑙
𝑖
𝑡
𝑦
λ
q
	​

⋅L
quality
	​

（q_vis 的监督可由弱标签：全局亮度/对比度统计）。

模态 Dropout：以小概率屏蔽 VIS 或降权，逼迫模型在极端失衡时依然可用（与 Q‑DCFM 协同）。

角度回归：采用周期性角度分布或分类+回归混合，提升弱纹理下角度稳定性。

推理策略：启用 IA‑NMS；在平均亮度低于阈值时，自动切换为“IR 先验权重”。

4) 评测与消融（建议写进论文的实验清单）

主结果：DroneVehicle / VEDAI 上，mAP_{0.5:0.95}、mAP_{r}（旋转IoU）、Angle‑Error，并将测试集按亮度分箱（如 Q1 最暗到 Q4 最亮）分别报告。
GitHub
+1

消融：

DMM → +Q‑DCFM → +D‑KD → +LLIE → +IA‑NMS 的逐步增益。

退化强度（低照、噪声、模糊）× 模型组件交互图。

早期融合替代实验（效率/精度权衡）。
arXiv

效率：FLOPs/Params/吞吐量（640 或 1024 短边），报告暗场景吞吐（LLIE on/off）。

可解释性：展示 q_vis 热力图与融合权重分布，验证“坏 VIS 区域更多依赖 IR”。

5) 值得系统阅读/引用的高质量文献与代码（按主题分栏）
A. 你的基线与代码

DMM（TGRS 2025 / arXiv 2024.07）：提出 DCFM+MTA+TPA，Mamba 降复杂；遥感 oriented 检测，多谱融合。官方代码基于 MMRotate。
arXiv
+1

B. 质量/照度感知的 RGB‑T 融合与“模态失衡”

IGT（Illumination‑guided RGB‑T with Transformers）：用照度权重引导融合/校正，是“照度感知门控”的经典做法。
ScienceDirect

Learning a Robust RGB‑Thermal Detector for Extreme Modality Imbalance（2025）：显式建模模态质量并做自适应交互，与你的“低质量 VIS”问题高度对口。
arXiv

QFDet & RGBTDronePerson（UAV 场景）：提出Quality‑aware的 RGBT 融合检测器与无人机大规模数据。思路可迁移。
nnnnerd.github.io

Gated weighted normative fusion（2023）：轻量的跨模态门控融合范式，可作为 Q‑DCFM 的“低成本”参考。
SpringerLink

Rethinking Early‑Fusion（2024）：若要做部署友好型高速方案，建议参考其 early‑fusion 提升策略。
arXiv

C. 低照增强与“增强‑检测”联合优化

Dynamic Low‑Light Enhancement for Object Detection（ICPR 2020）：端到端“增强→检测”联训的早期代表，强调“为检测服务”的增强目标。
wuyirui.github.io

Adaptive Low‑Light Enhancement via Joint Global‑Local Adjustment（2025）：新近轻量 LLIE，适合作为可插拔子网。
arXiv

低照检测 via 自适应增强（2025）：近期低照检测与增强的整合思路，可参考损失与策略。
ScienceDirect

综述：Low‑light Multimodal Object Detection（2025）：了解该方向全景与常见陷阱/数据偏置。
ScienceDirect

Infrared‑Visible Image Fusion Meets Object Detection（2025, Remote Sensing）：从“融合与检测一体化”角度讨论挑战与联合优化策略。
MDPI

D. Mamba 在视觉/遥感检测中的可用积木

Spatial‑Mamba（2024–2025）：结构感知的状态融合，适合二维视觉特性。
arXiv

LS‑MambaNet（2025, Remote Sensing）：大条带卷积 + Mamba，面向遥感检测难点。
MDPI

Mamba‑YOLO（AAAI 2025）：SSM 与实时检测结合的基线参考。
AAAI Open Access Journal

OriMamba（2025）：面向定向检测的 SSM 架构定制。
ScienceDirect

RemoteDet‑Mamba（2024）：多模态遥感检测 + “四向选择性扫描”融合策略。
arXiv

E. 数据与评测参考

DroneVehicle（RGB/IR 对、含 OBB）：适合你主题；官方描述与复现实用信息。
GitHub
+1

VEDAI（多光谱/多朝向/阴影变化）：DMM 同样使用；可作域泛化测试。
downloads.greyc.fr

实用资源汇总：Awesome‑RGBT‑Fusion / Awesome‑RGBT（含论文与代码导航）。
GitHub
+1

6) 一段可直接上手的实现草图（伪代码示意）

目标：在 DMM 的 DCFM 前后各插一个“质量估计 + 融合门控”，并在训练加上蒸馏/照度感知 NMS。

# 伪代码/结构示意（基于 MMRotate-style registry）
class QualityEstimator(nn.Module):
    def forward(self, x_vis):
        q = self.quality_head(x_vis)   # [B,1,H,W]: 亮度/噪声/模糊综合分数
        return q.clamp(0,1)

class QDCFM(nn.Module):
    def forward(self, f_vis, f_ir, q_vis):
        alpha = self.mapper(q_vis)     # 将质量分数映射到融合门控
        f_fused = alpha * f_vis + (1 - alpha) * f_ir
        # 然后送入 Mamba block 做选择性扫描/状态更新
        return self.mamba(f_fused)

# 训练损失（示意）
L = L_det + λ_q * L_quality_pred + λ_kd(q_vis) * L_kd(IR_teacher, VIS_student)


推理阶段在 NMS 前做：

if mean_brightness(vis_img) < τ:
    score_ir = score_ir * w_hi
    score_vis = score_vis * (1 - w_hi)
# 进入 IA-NMS


（把它们落到你的 inference.py / nms.py 即可；IA‑NMS 思路可参考 DroneVehicle 的 illumination‑aware NMS 描述。）
GitHub

7) 里程碑式实验计划（便于投顶刊/会）

主张：质量感知的 Mamba 融合（Q‑DCFM）能在 VIS 退化时显著提升 OBB 检测稳定性与角度精度。

强对比：DMM vs DMM+Q‑DCFM / +D‑KD / +LLIE / +IA‑NMS。

跨数据/域：DroneVehicle（昼/夜切分）→ VEDAI；必要时加上“夜景弱标注无监督自训练”。

可解释性：展示 q_vis 与融合权重的空间相关性；低照区域 IR 占比上升。

效率：报告 FLOPs/吞吐；给出一个 early‑fusion 提升的快速版本对照。
arXiv

小结

关键创新点：把“质量/照度感知”直接注入到 DMM 的 Mamba 融合机制中（Q‑DCFM），辅以“IR→VIS 蒸馏”与“端到端轻量增强”，再用“照度感知 NMS”闭环收尾。

可发表性：方向与当下趋势一致（低照多模态、SSM/Mamba 在遥感检测），且与 DMM 有明确结构差异和可验证的 ablation 路线。
ScienceDirect
+1

如果你愿意，我可以把 DMM 的训练配置（MMRotate）按上面的模块改造成一份最小可复现实验配置（含数据增强与损失权重），并给出 DroneVehicle 的亮度分箱评测脚本。
```

**SCRDet++: Detecting Small, Cluttered and Rotated Objects via Instance-Level Feature Denoising and Rotation Loss Smoothing**

1. 提出了实例级去噪：减少类间特征耦合和类内特征模糊，抑制背景(INLD模块)