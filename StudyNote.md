# StudyNote

## 05-09-19

> dos窗口清屏指令 cls
>
> 切换盘符：d:
>
> 进入文件夹：cd path

1. python Console是交互模式,编码
2. python Terminal是命令行模式相当于打开了cmd窗口，可以进行pip等操作

**rnn简单实现**

```python
import torch
# 参数
seq_len = 3#数据个数
batch_size = 1
hidden_size = 2#输出层维度
input_size = 4#输入层维度
# rnn_cell
# 本质上是一个线性层
cell = torch.nn.RNNCell(input_size=input_size, hidden_size=hidden_size )
# 数据集
dataset = torch.randn(seq_len, batch_size, input_size)
hidden = torch.zeros(batch_size, hidden_size)#初始化零向量
for idx, input in enumerate(dataset):
    print("Input size:", input.shape)
    hidden = cell(input,hidden)
    print("Output size",hidden.shape)
    print(hidden)

```

**cnn**

```python
import torch
from torch import nn
class my_cnn(nn.Module):
    def __init__(self):
        super().__init__()
        self.module=nn.Sequential(
            nn.Conv2d(3,3,3,1,1)

        )
    def forward(self,x):
        return self.module(x)
my_cnn = my_cnn()
a = torch.randn(2,3,32,32)
result = my_cnn(a)
print(result)

```

**self attention**



> 词汇编码：
>
> one-hot Encoding
>
> apple=[1,0,0,0,0,0...]
>
> bag=[0,1,0,0,0,....]
>
> Word embedding

**multi-head self attention**

> 寻找多种相关系

**positional Encoding**

> 加入位置信息

**self attention for image**

**transformer**

> transformer是seq2seq的模型(eg:机器翻译,语音辨识)
>
> **masked-self-attention**
>
> **cross attention**
>
> q来自decoder k和v来自encoder

![1758267627498](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758267627498.png)

**attention**

## 05-09-20

**vscode远程连接服务器**

> ctrl+p:>python select interpeter
>
> ctrl+`打开终端

**跑c2former代码**

> readme.md文档叙述跑代码流程
>
>  **MMEngine** 是一个由商汤科技（SenseTime）旗下开源算法团队 OpenMMLab 开发的深度学习训练框架，旨在为各类深度学习任务提供灵活、高效且统一的基础架构支持 
>
> **OpenMMLab** 包含一系列针对不同计算机视觉任务的算法库，主要包括：
>
> - **基础库**：MMCV（核心工具库）、MMEngine（训练框架）、MIM（包管理工具）
>
> - 算法库
>
>   ：
>
>   - 目标检测：MMDetection
>   - 图像分类：MMClassification
>   - 语义分割：MMSegmentation
>   - 目标跟踪：MMTracking
>   - 姿态估计：MMPose
>   - 视频理解：MMAction2
>   - 3D 视觉：MMDetection3D
>   - 生成式模型：MMGeneration
>   - 医学影像：MMSegmentation（医学方向）、MMRotate（旋转目标检测）等
>
> 这些库共享统一的设计规范和技术栈（基于 PyTorch），可相互兼容和组合使用。
>
>  **MMDetection**  是 OpenMMLab 生态中专注于**目标检测**任务的开源算法库，提供了丰富的目标检测、实例分割和全景分割算法的实现，是计算机视觉领域最受欢迎的目标检测工具库之一。 
>
> 1. ### 核心特点
>
> 2. 1. **算法覆盖全面**：实现了主流目标检测算法，包括 Faster R-CNN、YOLO、SSD、RetinaNet、Mask R-CNN（实例分割）、Cascade R-CNN 等，同时包含许多 SOTA（State-of-the-Art）模型。
>    2. **模块化设计**：将检测流程拆分为数据加载、骨干网络、neck 层、检测头、损失函数等独立模块，方便用户灵活组合和定制模型。
>
>  mim uninstall mmcv:卸载包
>
>  mim uninstall mmcv
>
> **安装mmcv-lite**
>
> mim install mmcv-lite==version
>
> https://download.openmmlab.com/mmcv/dist/cu126/torch2.8.0/index.html

## 05-09-21

**门控机制**

>  **门控机制（Gating Mechanism）是解决序列数据处理核心痛点的关键技术**，其本质是通过 “选择性控制” 实现对信息的**筛选、记忆与遗忘**，从而让模型更高效、精准地处理长序列数据（如文本、语音、时间序列等）。它的核心价值在于解决传统模型的固有缺陷，并赋予模型更灵活的信息处理能力。 

**安装mmcv需要对应pytorch与cuda的版本**

**torch2.4 cuda 11.8**

> ```
> pip install mmcv==2.2.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.4/index.html
> ```

> torch2.1 cuda 11.8
>
> pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html
>
> conda install pytorch=0.1.10 -c soumith :可用来降低pytorch版本

## 05-09-22

![1758506129614](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758506129614.png)

> C2Former 用到的 `_ext`（带 `top_pool_forward`）是 **自定义 CUDA 算子**。
>  这类算子必须用 `nvcc` 来编译，才能生成 `.so` 动态库。
>
> 目前：
>
> - PyTorch 能跑 CUDA（说明你装了带 CUDA 的 PyTorch wheel），
> - 但是系统里没有 **完整的 CUDA toolkit** → 导致扩展编译失败。

> 安装mmdet方式 冲github上下载
>
> pip install 安装
>
> pip uninstall 卸载

2ANet（Single-Stage Scale-Aware Network）是一种用于目标检测的深度学习模型，主要针对尺度变化较大的目标检测任务进行优化。以下是关于 S2ANet 的关键信息：

### 核心特点

1. **单阶段检测框架**：基于单阶段检测器（如 FCOS）构建，无需复杂的两阶段流程，兼顾检测速度和精度。
2. **尺度感知设计**：通过引入尺度感知模块（Scale-Aware Module），有效处理不同尺度目标的检测问题，尤其在小目标和大目标检测上表现出色。
3. **自适应特征选择**：能够根据目标的尺度大小，自适应地选择合适层级的特征图进行检测，解决了传统特征金字塔网络（FPN）中特征匹配不精准的问题。
4. **锚框无关机制**：采用无锚框（anchor-free）设计，避免了传统锚框方法中锚框参数调优的复杂性，同时减少了计算开销。

## 05-09-23

>   PyTorch 1.7.1+cu101 版本不支持 NVIDIA RTX 4090 显卡（Ampere 架构）。 

> torchvision-0.9.1+cu111-cp38-cp38-linux_x86_64.whl
>
> torch-1.8.1+cu111-cp38-cp38-linux_x86_64.whl
>
> 支持NVIDIA RTX 4090显卡
>
> 不需要coolkit也可以跑起来
>
> python 3.8.20

>
>
>LLVIP 是一个用于低光视觉的可见光 - 红外配对数据集。
>
>该数据集由北京邮电大学的研究人员创建，包含 30976 张图像，即 15488 对可见光和红外图像，其中大部分是在非常黑暗的场景下拍摄的。所有图像在时间和空间上都严格对齐，数据集中的行人被标记，标注类别包括行人、自行车、汽车、摩托车、公交车、火车、卡车、交通灯、消防栓、街道标志、狗、滑板、婴儿车、电动车、其他车辆等
>
>DAI（Vehicle Detection in Aerial Imagery）是一个专门用于航空影像中车辆检测的公开数据集。以下是其详细介绍：
>
>- **数据规模**：包含来自犹他州 AGRC 的 1210 张 1024×1024 的航空图像，空间分辨率为 12.5cm，共包含 3640 个车辆实例。
>- **类别构成**：共包含 9 种车辆类别，分别是轿车、卡车、露营车、公交车、货车、其他车辆、船只、飞机、农用车辆。
>- **图像特点**：图像采集于 2012 年春季，每张图像都有四个未压缩的彩色通道，包括三个 RGB 彩色通道和一个近红外通道。
>- **标注方式**：每个目标实例都通过旋转边界框进行标注，以适应航空影像中车辆的任意方向排列特性，标注信息采用 XML 格式存储。
>- **应用场景**：该数据集主要用于空中图像中的分类、检测以及计数任务，可应用于自动驾驶辅助系统开发、智慧城市规划管理、灾害应急响应决策支持、农业监测与作物健康分析等领域。
>
>FLIR 数据集是由 Teledyne FLIR 提供的一个公开可用的热成像数据集，主要用于支持无人驾驶汽车辅助夜视系统的深度学习模型训练，也可用于图像融合、目标检测等其他计算机视觉任务。以下是其详细介绍：
>
>- **数据规模**：整个数据集由超过 34,000 张高质量图像组成，其中分为训练集（31,954 张）、验证集（2,494 张）和测试集（386 张）。
>- **类别构成**：涵盖了多个类别的目标，包括行人、自行车、汽车以及狗等，这些类别覆盖了常见的交通参与者，能够满足复杂环境下的目标检测需求。
>- **场景条件**：数据集中包含大量具有不同光照条件和角度变化的图像，尤其是在夜间或低光环境下拍摄的热成像图片，这种多样性使得训练出的模型具备更高的鲁棒性和泛化能力。
>- **标注格式**：数据集提供.vbb 和.txt 两种形式的标注文件，方便研究人员根据具体需求选择合适的解析方式

## 05-09-24



![1758681085294](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758681085294.png)

> 将voc格式转换为yolo格式
>
> ![1758681895493](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758681895493.png)

> JPEgImages:存放的是图片
>
> Annotations:存放的是标注

**将voc数据格式转换为yolo格式**

![1758687021591](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758687021591.png)

![1758701407411](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758701407411.png)

![1758701424915](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758701424915.png)

**跑代码选择不同GPU**

> ```bash
> # 仅使用第0块GPU（索引从0开始）
> export CUDA_VISIBLE_DEVICES=0
> 
> # 使用第0和第2块GPU
> export CUDA_VISIBLE_DEVICES=0,2
> 
> # 不使用GPU（仅用CPU）
> export CUDA_VISIBLE_DEVICES=-1
> ```
>
> 然后在该终端中运行代码（如 `python train.py`）

**精确率**： **模型预测为 “正例” 的结果中，真正属于 “正例” 的比例** 

**召回率**：**真实的正例里，有多少被找到了**

- 精确率：**“说对的正例占比”**，核心是 “少犯错”；
- 召回率：**“找到的正例占比”**，核心是 “多覆盖”

**map**: 

AP 是**单个类别**的性能指标，代表该类别的 “平均精确率”，计算逻辑是：

1. 按 “预测置信度” 从高到低排序所有预测结果；
2. 依次取前 k 个预测结果（k=1,2,...N），计算对应的 Precision 和 Recall；
3. 用这些（Recall, Precision）点绘制**P-R 曲线**（横轴 Recall，纵轴 Precision）；
4. 计算 P-R 曲线下的面积（AUC），即为该类别的 AP。

> 注：不同标准的 AP 计算方式略有差异（如 VOC 数据集的 “11 点插值法”、COCO 数据集的 “逐点积分法”），但核心都是 “P-R 曲线下的面积”。

#### 最终指标：mAP（Mean Average Precision，平均平均精度）

mAP 是**所有类别的 AP 的平均值**，公式为：`mAP = (AP₁ + AP₂ + ... + APₙ) / n`

**实验结果**

**yolo**

![1758710555593](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758710555593.png)

![1758710602081](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758710602081.png)

**yolo_transformer**

![1759132810118](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759132810118.png)

 **增加fem(特征增强模块)**

![1759151144615](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759151144615.png)

`.pyc` 文件是 **Python 字节码文件**，是 Python 解释器将源代码（`.py` 文件）编译后生成的中间文件，用于优化程序的执行效率。 

**论文实验结果**

![1758783828994](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758783828994.png)

## 05-09-25

 **gelu激活函数**

GELU（Gaussian Error Linear Unit）是一种常用的神经网络激活函数，近年来在 Transformer 等模型中被广泛采用（如 BERT、GPT 等）。它结合了高斯分布的概率特性与线性变换，相比 ReLU 等激活函数，在某些场景下能带来更好的性能。 

**global average pooling**

Global Average Pooling（全局平均池化，简称 GAP）是深度学习中一种常用的特征处理技术，主要用于卷积神经网络（CNN）中，起到替代全连接层、减少参数数量并增强模型泛化能力的作用。

### 核心原理

全局平均池化的操作非常直观：

1. 对于卷积层输出的特征图（通常形状为 `[H, W, C]`，其中 `H` 为高度、`W` 为宽度、`C` 为通道数）；
2. 对**每个通道**的所有元素计算平均值，得到一个标量（单个数值）；
3. 最终将 `C` 个通道转换为 `C` 个标量，形成形状为 `[1, 1, C]` 或 `[C]` 的输出。

简单来说，就是把每个通道的二维特征图 “压缩” 成一个平均值，保留通道维度的同时消除空间维度（高度和宽度）。

### 与传统池化的区别

- **局部池化（如 Max Pooling、Average Pooling）**：作用于特征图的局部区域（如 2×2 窗口），输出仍保留一定的空间维度；
- **全局平均池化**：作用于**整个通道**的所有元素，直接将每个通道压缩为一个值，彻底消除空间信息。

### 主要优势

1. **减少参数数量**：替代全连接层时，避免了大量权重参数，显著降低模型复杂度，减少过拟合风险；
2. **增强平移不变性**：通过全局平均，对输入图像的微小位移更不敏感，提升模型的鲁棒性；
3. **自然衔接分类任务**：若任务是分类（类别数为 `K`），可将 GAP 的输出（维度 `C`）通过一个简单的线性层映射到 `K` 个类别，逻辑更直接；
4. **避免空间信息丢失的盲目性**：相比直接展平特征图（Flatten），GAP 通过平均保留了每个通道的全局统计信息，更有意义。

**layer norm**

Layer Normalization（层归一化，简称 Layer Norm）是深度学习中一种重要的归一化技术，主要用于解决神经网络训练中的内部协变量偏移问题，让模型训练更稳定、收敛更快。它在 Transformer 等现代架构中被广泛应用。

### **核心原理**

Layer Norm 的核心是对**单个样本在某一层的所有神经元输入**进行归一化处理，具体步骤如下：

1. 计算该层所有输入数据的均值（μ）和方差（σ²）

2. 用这些统计量对输入进行标准化，使结果均值为 0、方差为 1：

   

   ```
   x_normalized = (x - μ) / √(σ² + ε)
   ```

   

   （ε 是极小值，防止分母为 0）

3. 引入可学习的缩放参数（γ）和偏移参数（β），让模型自主调整归一化后的分布：

   

   ```
   y = γ * x_normalized + β
   ```

 **GIoU Loss**（Generalized Intersection over Union Loss，广义交并比损失）是计算机视觉领域中用于**目标检测任务**的一种损失函数，主要用于优化目标检测框（Bounding Box）的定位精度。它是对传统**IoU Loss**的改进，解决了 IoU Loss 在检测框无重叠时无法提供有效优化方向的问题。 

PyTorch 的自动求导机制中，**梯度会默认累积**（即每次调用 `loss.backward()` 时，新计算的梯度会加到参数的 `.grad` 属性中，而不是覆盖）。`opt.zero_grad()` 的作用就是**将所有参数的梯度清零**，避免前一次迭代的梯度影响当前迭代的计算。

### 为什么需要清零梯度？

神经网络的训练通常按 “迭代” 进行：

1. 前向传播计算预测值和损失；
2. 反向传播计算参数梯度（`loss.backward()`）；
3. 优化器更新参数（`opt.step()`）；
4. 进入下一次迭代，重复步骤 1-3。

如果不清零梯度，步骤 2 计算的梯度会与上一次迭代的梯度累加，导致参数更新错误（使用了历史梯度的总和）。



## 05-09-26

**embedding**

 在 PyTorch 中，`nn.Embedding` 是用于实现嵌入层（Embedding Layer）的类，主要用于将离散的整数索引（如单词 ID、类别标签）映射到连续的低维向量空间。它广泛应用于自然语言处理（NLP）中，将单词转换为词向量，也可用于其他需要将离散值编码为连续向量的场景 

 **nn.Parameter**

在 PyTorch 中，`nn.Parameter()` 是一个特殊的类，用于将张量（tensor）标记为模型的**可学习参数**（learnable parameters）。这些参数会被自动纳入模型的参数列表（`model.parameters()`），并在训练过程中通过反向传播更新 

**残差连接和层归一化**

**yolov1损失函数**

![1758875110089](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758875110089.png)

 **giou**

GIoU 在 IoU 的基础上，增加了对 “两框最小包围框” 的考量，核心思想是：**不仅关注重叠区域，还关注两框的 “空间分布紧凑性”** 

## 05-09-27

**OpenCV**（Open Source Computer Vision Library） 是一个开源的跨计算机视觉库，支持跨平台（Windows、Linux、macOS、Android、iOS 等），提供了丰富的图像处理和计算机视觉算法，广泛应用于目标检测、图像识别、视频分析、机器视觉等领域。

**Visdom** 是一个由 Facebook 开发的 **交互式可视化工具库**，主要用于实时可视化深度学习模型的训练过程、数据分布、图像结果等，尤其适合 PyTorch 生态系统（但也支持其他框架如 TensorFlow）。

它的核心功能是通过网页界面展示各类数据，帮助开发者直观地监控模型训练状态，例如损失值变化、准确率曲线、特征图可视化等

 **tqdm** 是 Python 中一个常用的 **进度条库**，名字来源于法语 “*tqdm*”（意为 “*进展*”）。它能为循环、迭代过程添加直观的进度条，显示完成百分比、剩余时间、迭代速度等信息，让长时间运行的任务状态一目了然 

**labelImg**

![1758942732938](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758942732938.png)

## 05-09-28

DroneVehicle 数据集是由天津大学收集、标注的大型无人机航拍车辆数据集。

该数据集所有图像均包含 RGB 和红外两个版本，可用于多模态训练任务。数据集由 56,878 幅图像组成，共有 155,32 对（31,064 幅）图像，含 441,642 个标注实例。数据集中包含 5 种车辆类型标注，分别是 car、bus、van、truck、freight car。标注已经处理成 TXT 格式，包含水平框和旋转框两个版本，支持 YOLO 系列直接训练。

**往cft加入数据增强模块**

**特征增强**（Feature Enhancement）模块是机器学习与计算机视觉领域中，**针对模型提取的 “特征表示” 进行优化、强化或重构，以提升特征质量和判别能力，并最终改善模型任务性能**的关键组件。它与 “数据增强” 的核心区别在于：

- 数据增强作用于**原始输入数据**（如图像、文本），通过变换生成新样本；
- 特征增强作用于**模型中间层输出的特征**（如 CNN 的卷积特征图、Transformer 的注意力特征），通过算法优化特征的表达能力。

![1759054289948](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759054289948.png)

**x.permute()**可以改变张量的次序

![1759060419901](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759060419901.png)

![1759060430005](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759060430005.png)

![1759060438939](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759060438939.png)

## 05-09-29

**跨域**

“域”（Domain）指数据的**采集环境或分布来源**，本质是 “数据的统计分布背景”。一个 “域” 通常由两部分定义：

- **源域（Source Domain）**：有充足标注数据、模型已训练完成的 “已知环境” 数据（例如，在 “晴天” 环境下采集的图像数据集）；
- **目标域（Target Domain）**：标注数据稀缺或无标注、模型需要适配的 “新环境” 数据（例如，在 “雨天” 环境下采集的图像数据集）。

**跨域**则是指：**解决 “源域” 与 “目标域” 数据分布不一致（Domain Shift）的问题**，让在源域训练好的模型能够在目标域上正常工作（甚至达到与源域相近的性能）。

**低频特征与高频特征**

- **低频波段**：对应图像中 “灰度 / 颜色变化缓慢” 的区域（比如一片纯色的天空、平滑的墙面）；
- **高频波段**：对应图像中 “灰度 / 颜色变化剧烈” 的区域（比如物体的边缘、文字的轮廓、图像中的噪声点）。

**旋转目标检测**

 在目标检测领域，**旋转目标检测（Rotated Object Detection）** 是针对 “非轴对齐目标”（即目标在图像中呈现任意角度旋转，而非正方向水平 / 垂直摆放）的一种精准检测技术。它解决了传统目标检测（Axis-Aligned Bounding Box, AABB）无法精准框选旋转目标的痛点，核心是通过 “带角度的边界框” 实现对旋转目标的像素级精准定位。 

**空间金字塔**

**FPN**

  在计算机视觉领域，**FPN（Feature Pyramid Network，特征金字塔网络）** 是一种专门用于解决 “多尺度物体检测与识别” 问题的特征提取架构。其核心思想是通过构建 “多尺度特征金字塔”，让模型同时利用 “高层语义特征”（适合检测大物体）和 “低层细节特征”（适合检测小物体），从而突破传统卷积网络 “单尺度特征表达不足” 的局限。  

**RPNHead**

 在计算机视觉的**目标检测**任务中（尤其是基于 Faster R-CNN、RetinaNet 等两阶段 / 单阶段检测框架），**RPNHead（Region Proposal Network Head，区域提议网络头）** 是**RPN（区域提议网络）的核心计算模块**，其核心功能是 “在特征图上预测‘可能包含物体的候选区域（Region Proposal）’”，本质是将 “抽象的特征图” 转化为 “具体的物体候选框 + 物体存在概率”，为后续的目标分类与精准定位提供 “候选种子”。 

**ROIHead**

 在计算机视觉的**目标检测任务**中（尤其是以 Faster R-CNN、Mask R-CNN 为代表的 “两阶段检测框架”），**ROIHead（Region of Interest Head，感兴趣区域头）** 是负责 “对候选区域（ROI）进行精准处理” 的核心模块 —— 其核心功能是**接收 RPN（区域提议网络）生成的 “可能包含物体的候选框”，进一步完成 “物体多分类” 和 “候选框精准位置回归”**，最终输出 “具体是什么物体” 以及 “物体的精确边界框”，是两阶段检测中 “第二阶段” 的核心执行单元 

**ROI Transformer**

 RoI Transformer 是一种用于**改进目标检测和实例分割性能**的技术，特别适用于**旋转目标检测任务**。它是在 Faster R-CNN 等两阶段检测框架的基础上进行改进的，旨在解决传统方法在处理旋转目标时存在的一些问题 .

**RotatedRPNHead**

RotatedRPNHead 是旋转区域提议网络（Rotated Region Proposal Network，RRPN）的核心模块，主要用于在旋转目标检测任务中生成旋转候选框。

RotatedRPNHead 的工作原理与传统的 RPNHead 类似，但它针对旋转目标检测进行了改进。它通常会在特征图上使用旋转锚点（Rotated Anchor），这些锚点具有不同的角度、尺度和宽高比。例如，可能会在每个位置放置 54 个不同角度、尺度和宽高比（3 个 scales×3 ratios×6 角度）的锚点。通过对这些旋转锚点进行分类和回归操作，RotatedRPNHead 可以预测出可能包含旋转物体的候选区域，并输出这些候选区域的位置和旋转角度等信息。

与传统的 RPNHead 相比，RotatedRPNHead 的优势在于能够更好地适应旋转目标的检测需求，提高检测的准确性和召回率。然而，由于引入了旋转锚点，RotatedRPNHead 也会增加一定的计算量和内存占用

**mmrotate**

 MMRotate 是一个基于 **PyTorch** 和 **OpenMMLab** 框架的开源工具箱，专门用于 **旋转目标检测** 任务。它集成了多种先进的旋转目标检测算法，提供了统一的代码框架、预训练模型和评估工具，极大地简化了旋转目标检测的研究与应用流程 

## 05-10-01

**whoami** 查看用户名

**安装依赖** pip install -r requirements/all.txt

## 05-10-04

安装mmcv-full 1.4.8版本

命令行调试python代码

## 05-10-07

> cft:训练是删除train.cache和val.cache文件

> 清除训练就缓存
>
>  rm /home/mengjie/model/multispectral-object-detection/dataset/rgb/labels/train.cache 

加了fem模块后：放在exp74

## 05-10-08

**加了fem模块后**

**train**

![1759885106610](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759885106610.png)**test**

![1759885406803](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759885406803.png)

**test_fem**

![1759885674755](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759885674755.png)

**detect**

![1759885902866](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759885902866.png)

![1759886217455](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759886217455.png)

**没加fem**

![1759888421043](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759888421043.png)

![1759888445848](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759888445848.png)

**去掉fem**

![1759891675381](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1759891675381.png)



**加了HFP模块**

Logging results to runs/train/exp79。

**pip install -v -e .**源码安装

> 安装mmdet mmrotate直接上github下载源码安装。
>
> pip install -v -e .

**可变形卷积**

 可变形卷积（Deformable Convolution）是在卷积采样位置上引入可学习的偏移，使网络能够自动适应形变、视角差异和空间错位，从而实现更灵活、更精准的特征对齐。 

yolo26.md

 [ultralytics/docs/en/models at main · ultralytics/ultralytics](https://github.com/ultralytics/ultralytics/tree/main/docs/en/models) 

**HFP**

>   HFP 作为即插即用模块，特别适用于微小目标占比低、特征弱且易被背景干扰的检测场景，通过高频特征增强来突出细节与边缘，从而提升检测精度 

**作用**

> **小目标检测任务（Tiny Object Detection）**
>
> - 卫星/遥感图像中的飞机、船只、车辆
> - 无人机航拍中的行人、交通标志
> - 自动驾驶场景中的远距离路牌、行人
> - 视频监控中小比例人物或物体
>
> **背景复杂、干扰多的场景**：例如海面船只检测、城市交通监控，小目标往往被噪声和背景淹没，HFP 可以提升目标显著性



![1760101552248](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1760101552248.png)

## 05-10-09

**ccldet实验结果**

![1760329723170](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1760329723170.png)

**debug运行python文件，在launch.json文件中添加args参数**

> ![1760335767043](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1760335767043.png)



**c2former跑通了**

**标注文件要加上_tir.txt**

**红外图像要加上_tir后缀名**

**val标注文件要加上_tir后缀名**

![1760341810287](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1760341810287.png)

**ccldet**

> 报错。![1760346891513](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1760346891513.png)

**c2former论文结果**

![1760353561985](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1760353561985.png)

**数据集加载文件：/home/mengjie/model/C2Former/mmrotate/datasets/dronevehicle.py**

**小批量数据测试c2former**

![1760359017043](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1760359017043.png)

![1760359029642](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1760359029642.png)

![1760359041990](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1760359041990.png)

![1760359056437](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1760359056437.png)

**dronevehicle数据集**

**找引用了flir数据集的论文**

**从中找baseline**

**搜Cross-Modality Fusion Transformer for Multispectral Object Detection名字在引用中找最新的**

**408帧**

591帧

## 05-10-15

**c2former测试结果**

latest.pth

![1760492009701](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1760492009701.png)

**661帧红外消失**

## 05-10-16

**跑ccldet**

> 现有问题:数据加载问题

## 05-10-17

**看ccldet数据加载源码**

**dronevehicle.py文件**

```python
#配置文件
dataset_type = 'DroneVehicleDataset'
data_root = '/home/mengjie/model/data/ccldet_test/'  # 你的数据根目录

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    train=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='images_RGB/train+images_IR/train',     # 注意这里是用 + 连接的字符串
        img_prefix='images_RGB/train+images_IR/train',   # 同上
        pipeline=train_pipeline
    ),
    val=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='images_RGB/val+images_IR/val',
        img_prefix='images_RGB/val+images_IR/val',
        pipeline=test_pipeline
    ),
    test=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='images_RGB/test+images_IR/test',
        img_prefix='images_RGB/test+images_IR/test',
        pipeline=test_pipeline
    )
)

```

> IR标注文件不需要权重信息保留9个数字
>
> IR标注文件与RGB标注文件行数要一致

## 05-10-20

**安装环境**

> pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu118 

![1760936314378](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1760936314378.png)

## 05-10-22

- 你的系统上当前 **检测到 CUDA 13.0**（可能是驱动自带的 Runtime）。
- 但是你安装的 PyTorch 是 **11.8 编译的**。
- PyTorch 的 C++ 扩展要求 **编译时和 PyTorch 使用同一版本的 CUDA**，所以报错。

1. mmcv
2. mmdet
3. mmrotate

 **S2ANet**（Single-Shot Alignment Network）是一种针对**旋转目标检测**的单阶段深度学习网络，专门用于解决具有方向性的目标（如遥感图像中的飞机、舰船、建筑物等）检测问题。其核心设计围绕 “特征对齐” 展开，以提升旋转目标检测的精度和效率。 

**fpn**

 FPN（Feature Pyramid Network，特征金字塔网络）是一种用于**多尺度目标检测与识别**的深度学习架构组件，核心作用是高效融合不同层级的特征，解决传统网络中 “小目标检测精度低” 的问题。 



1. backbones:从输入图像提取视觉特征
2. neck:融合特征，使特征具有高分辨率和强语义特征
3. dense_heads:存放密集预测头，是单阶段旋转检测器的核心组件
4. roi_heads:两阶段旋转检测器的核心组件
5. detectors:将backbones,neck,dense_heads串联起来

## 05-10-23

**python ./tools/test.py ${CONFIG_FILE} ${CHECKPOINT}**

> config_file：配置文件
>
> checkpoint:模型权重文件

**DMM实验结果**

**train**

![1761198827740](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1761198827740.png)

**test**

![1761199592836](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1761199592836.png)

**论文实验结果**

![1761199636589](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1761199636589.png)

**transformer**

1. 但模态注意力可以学习模态内部的特征依赖
2. 跨模态注意力可以学习不同模态间的特征对应与互补信息

## 05-10-24

**向网络中插入模块，需要注意device以及dtype**

```python
 fem = FEM(c, c).to(rgb_fea.device)
 fem = fem.to(rgb_fea.dtype)
 rgb_fea = fem(rgb_fea)
 ir_fea = fem(ir_fea)
```

## 05-10-27

曼巴（Mamba）在长序列任务中具有效率高和复杂度低的优势，主要是因为它采用了结构化状态空间模型（SSM）来替代传统的注意力机制。具体原因如下：

- **线性时间复杂度**：传统 Transformer 的自注意力机制具有*O*(*L*2*d*)的时间复杂度和*O*(*L*2)的空间复杂度，其中*L*为序列长度，*d*为隐藏维度。而曼巴通过状态空间模型实现了*O*(*L**d*)的线性时间复杂度和*O*(*L*)的线性空间复杂度，其计算复杂度与序列长度呈线性关系，远优于 Transformer 的二次方复杂度，使其能够高效处理长度达到百万级别的序列。
- **高效并行计算**：曼巴中的状态空间模型的序列运算可以卷积化，通过设计适当的卷积核将序列运算转化为卷积运算，而卷积运算在计算机中可进行并行计算，大大加速了模型的计算速度。此外，曼巴还采用了多线程进行并行计算，对于每个序列利用结合律进行乱序计算，最后通过累加求取结果，进一步提升了处理效率。
- **选择性机制**：曼巴引入了选择性机制，使得状态转移矩阵能够根据输入内容动态调整。具体而言，参数*B*、*C*和步长Δ不再是固定值，而是通过输入依赖的函数计算得出。这种选择性机制使得模型能够根据输入的重要性动态调整信息的保留和遗忘程度，从而在处理长序列时保持关键信息的同时过滤冗余内容，提高了模型的效率和性能。



## 05-10-29

**在DMM中加入特征增强模块**

**1.创建模块文件**

**路径放在mmrotate/models/modules/feature_enhance_module.py**

```
import torch
import torch.nn as nn
from mmengine.model import BaseModule
from mmrotate.registry import MODELS  # DMM 是基于 mmrotate 的框架

@MODELS.register_module()
class FeatureEnhanceModule(BaseModule):
    """简单的特征增强模块，可替换为你的结构"""

    def __init__(self, in_channels=[96, 192, 384, 768], out_channels=[96, 192, 384, 768]):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            ) for in_ch, out_ch in zip(in_channels, out_channels)
        ])

    def forward(self, feats):
        outs = []
        for i, feat in enumerate(feats):
            outs.append(self.blocks[i](feat))
        return tuple(outs)

```

 **2.注册模块**

`mmrotate/models/modules/__init__.py`  

```
from .feature_enhance_module import FeatureEnhanceModule

__all__ = ['FeatureEnhanceModule']
```

**3.修改配置文件**

```
model = dict(
    type="virRefineSingleStageDetector",
    ...
    backbone_vi=...,  # RGB主干
    backbone_ir=...,  # IR主干
    femblock=dict(    # 👈 新增
        type="FeatureEnhanceModule",
        in_channels=[96, 192, 384, 768],
        out_channels=[96, 192, 384, 768],
    ),
    fusblock=dict(
        type="DCFModule",
        in_channels=[96, 192, 384, 768],
        ...
    ),
    mtablock=dict(
        type="MTAttentionBlock",
        in_channels=[96, 192, 384, 768],
    ),
    neck=dict(
        type="mmdet.FPN",
        ...
    ),
)

```

**修改主模型结构**

```
def extract_feat(self, batch_inputs):
    feats_vi = self.backbone_vi(batch_inputs['img'])
    feats_ir = self.backbone_ir(batch_inputs['img2'])
    if hasattr(self, 'femblock'):
        feats_vi = self.femblock(feats_vi)
        feats_ir = self.femblock(feats_ir)
    feats = self.fusblock(feats_vi, feats_ir)
    feats = self.mtablock(feats)
    feats = self.neck(feats)
    return feats

```

```
[1,768,16,20]
[1,384,32,40]
[1,192,64,80]
[1,96,128,160]
```

## 05-10-30

**深度卷积**

 **CUDA_VISIBLE_DEVICES=0,1 python your_ddp_script.py **





![1761802971659](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1761802971659.png)





CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch --nproc_per_node 2  tools/train.py /home/mengjie/model/DMM/configs/dmm/dmm_s2anet_1x_dronevehicle.py 

**特征映射不变性**

**刚性配准非刚性配准**

## 05-10-31

1. 空间感知卷积： 核心目标是让卷积核（或卷积权重）**对不同的空间位置具有感知或自适应能力** 
   1. 强调显著区域，抑制噪声区域
2.  transformer架构[29]是一个更强大的全局特征提取网络。 
3. ![1761902626013](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1761902626013.png)

## 05-11-1

**cnn的归纳偏置**

## 05-11-2

> ![1762065050391](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762065050391.png)

**DMM**

> 替换通道注意力模块

## 05-11-3

![1762158727455](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762158727455.png)

> 有点推理快，无法建模长距离的依赖关系
>
> 串行：训练速度慢

**ssm**

![1762159088501](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762159088501.png)

* 状态方程
  * 当前的输入，上一时刻的隐藏层
* 输出方程
  * 当前隐藏层，当前输入

> vssblock:2,2,5,2层

**交叉熵损失函数**

![1762230302848](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762230302848.png)

## 05-11-5

![1762324715709](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762324715709.png)

get:真实目标数

dets:检测到的目标数

recall：召回率=检测到真实目标数/真实目标数，衡量漏检

 **Precision** ：=检测到真实目标数/检测到的目标数，衡量误捡

> 两卡训练指令：CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 tools/train.py \
>   /home/mengjie/model/DMM/configs/dmm/dmm_s2anet_1x_dronevehicle.py \
>   --launcher pytorch
>
> ![1762325474671](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762325474671.png)

**mamba**

![1762428648358](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762428648358.png)

## 11-08

**可视化**

**网络结构可视化**

**特征可视化**

## 11-10

**Visible-infrared object detection**

**dmm特征维度**

![1762841228459](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762841228459.png)





**Denoising diffusion models AND Visible-infrared object detection**

## 11-14

1. unet

2. 扩散模型

3. 特征图可视化

4. 论文

5. 解决方案

   ![1763193643473](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1763193643473.png)

## 11-16

**可视化**

1. 训练阶段：加hook
2. 推理阶段：grand包



~~~
mtablock_x_vi.shape <class 'list'>
x_vi[0].shape torch.Size([2, 96, 128, 160])
x_vi[1].shape torch.Size([2, 192, 64, 80])
x_vi[2].shape torch.Size([2, 384, 32, 40])
x_vi[3].shape torch.Size([2, 768, 16, 20])

fusblock_x.shape <class 'tuple'>
x[0].shape torch.Size([2, 96, 128, 160])
x[1].shape torch.Size([2, 192, 64, 80])
x[2].shape torch.Size([2, 384, 32, 40])
x[3].shape torch.Size([2, 768, 16, 20])

neck_shape <class 'tuple'>
x[0].shape torch.Size([2, 256, 64, 80])
x[1].shape torch.Size([2, 256, 32, 40])
x[2].shape torch.Size([2, 256, 16, 20])
x[3].shape torch.Size([2, 256, 8, 10])




~~~

## 11-26

**特征金子塔**

![1764163003291](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1764163003291.png)

