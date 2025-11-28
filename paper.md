# paper

## Cross-Modality Fusion Transformer for Multispectral Object Detection

> 主要是图像融合，通过transformer架构进行图像融合，增强图像信息。
>
> 使用的是对齐的图片进行融合

![1758786988624](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758786988624.png)

## Misaligned Visible-Thermal Object Detection: ADrone-based Benchmark and Baseline
整体网络架构：

![1758885528288](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758885528288.png)

**Spatial Feature Alignment Network**

> 将可见光特征图对齐。参考红外特征图，将可见光特征图对齐

![1758885655913](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758885655913.png)

**Object Search Rectification Module**

> 解决双流网络感受野一致的问题。
>
>  然而，双流网络提取的特征感受野大小是相同的，这可能导致可见特征映射可能不包含与热相对应的特征 

![1758885744652](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758885744652.png)

**Bidirectional Feature Correction Fusion Module**

>   无人机拍摄的图像经常被复杂的背景打断。通过多式联运相互作用，用另一种模式的特征来校正和校准这种噪声信息。 

![1758885803020](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1758885803020.png)