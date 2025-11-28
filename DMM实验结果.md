# DMM实验结果

**论文结果**

![1761199636589](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1761199636589.png)

## 

**使用作者训练权重结果为**

![1762226804330](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762226804330.png)

> 与论文一致

**自己训练**

**train**

![1762259249214](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762259249214.png)

**test**

![1762259716374](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762259716374.png)

**CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 tools/train.py \
  /home/mengjie/model/DMM/configs/dmm/dmm_s2anet_1x_dronevehicle.py \
  --launcher pytorch** 

**将ChannelAttention替换成ECAAttention模块**

![1762353529532](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762353529532.png)

**将ChannelAttention替换成ECAAttention之后参数**

![1762416604601](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762416604601.png)

**原本参数**

![1762416736886](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762416736886.png)

**ChannelAttention **

![1762418235281](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762418235281.png)

**ECAAttention**

![1762418303200](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762418303200.png)

**将mta模块替换后结果**

**test**

![1762584922595](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1762584922595.png)

## epoch 30

best_epoch

**test** 

![1764053077037](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1764053077037.png)

epoch_30

**test**

![1764054022457](C:\Users\acer\AppData\Roaming\Typora\typora-user-images\1764054022457.png)

