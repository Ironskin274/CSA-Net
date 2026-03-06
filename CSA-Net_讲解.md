# CSA-Net 结构与代码讲解（面向学过 U-Net 的读者）

这份文档结合仓库代码解释：CSA-Net 如何使用三张相邻切片 `(prev, center, next)` 同时做**切片内注意力**和**切片间注意力**，以及训练与数据准备方式。

## 1. 从 U-Net 视角理解 CSA-Net

如果你熟悉 U-Net，可以把 CSA-Net 看作：

- **编码器前半段**：先用 ResNetV2 从每张切片提特征（相当于更强的 encoder）。
- **核心创新**：在送入 ViT 之前，对三张切片特征做一个“2.5D 融合模块”：
  - `center <- next`（跨切片注意力）
  - `center <- prev`（跨切片注意力）
  - `center <- center`（切片内自注意力）
- **编码器后半段**：融合结果再做 ViT 的 patch embedding + Transformer encoder。
- **解码器**：使用类似 TransUNet 的 decoder + skip connection 做分割输出。

## 2. 三张切片是怎么进网络的

模型前向函数明确要求三张输入：

```python
logits = model(x_prev, x, x_next)
```

在 `VisionTransformer.forward` 中，输入顺序也是 `(x_prev, x, x_next)`，并在单通道图像时复制成 3 通道后再进入 Transformer 主体。

## 3. “切片间 + 切片内”注意力具体在哪里实现

### 3.1 位置：`Embeddings.forward`

在 `Embeddings.forward(self, x_prev, x, x_next)` 中：

1. 三张切片分别经过各自的 ResNetV2 特征提取器。
2. 然后做三路 attention：
   - `xt1 = cross_attention_multi_1(x, x_next)`：中心与后一张（跨切片）
   - `xt2 = cross_attention_multi_2(x, x_prev)`：中心与前一张（跨切片）
   - `xt3 = cross_attention_multi_3(x, x)`：中心与自身（切片内）
3. 三路特征拼接后降维，得到融合特征，再转成 patch token 并加位置编码。

### 3.2 注意力模块本质：Non-local cross attention

`NLBlockND_multicross_block` 的实现本质是非局部注意力：

- `theta(x_thisBranch)` 来自中心切片；
- `phi(x_otherBranch)` 来自参考切片（可能是 prev/next/self）；
- 计算 `f = phi_x @ theta_x`，softmax 后再对 `g(x_thisBranch)` 加权聚合。

因此当 `x_otherBranch` 是相邻切片时，就是**切片间注意力**；当 `x_otherBranch == x_thisBranch` 时，就是**切片内注意力**。

## 4. 数据集怎么准备（仓库实际流程）

### 4.1 原始目录（README 约定）

- `data/trainVol`：训练体数据
- `data/trainMask`：训练标注
- `data/testVol`：测试体数据
- `data/testMask`：测试标注

### 4.2 预处理脚本做了什么（`preprocessing.py`）

运行 `python preprocessing.py` 后：

1. 将 3D volume 按 z 轴切成 2D slice；
2. 图像切片做 CLAHE + 百分位归一化（1%~99%）；
3. 保存为 `.npy` 到：
   - `data/train_npz/trainingImages`
   - `data/train_npz/trainingMasks`
4. 自动生成：
   - `CSANet/lists/train.csv`
   - `CSANet/lists/train_image.txt`
   - `CSANet/lists/train_mask.txt`
   - `CSANet/lists/test_vol.txt`

## 5. 训练时三切片是怎么配对的？有“打乱切片”吗？

### 5.1 相邻切片配对逻辑

在 `CSANet_dataset.__getitem__`（训练分支）里：

- 先读取当前切片名，例如 `xxx_vol_slice_i`；
- 通过 `extract_and_increase_number` 生成 `i+1` 和 `i-1` 的切片名；
- 若相邻切片不存在（边界），`check_and_create_file` 会回退到当前切片，避免越界。

也就是：每个样本始终是 `(prev, center, next)` 邻域，不会跨病例乱配。

### 5.2 “有没有打乱切片”

- **样本顺序层面**：训练 DataLoader 使用 `shuffle=True`，会打乱 batch 里样本顺序。
- **邻域关系层面**：不会随机打乱 `prev/next` 配对，它们始终由当前切片索引决定（`i-1`, `i+1`）。
- **增强层面**：做了随机水平翻转（对三张图和 label 同步翻转）+ resize。

所以结论是：

- 有“**样本级打乱**”（shuffle）。
- 没有“**切片邻接关系打乱**”。

## 6. 训练流程（你可以直接跑）

1. 安装依赖：`pip install -r requirements.txt`
2. 下载 ViT 预训练权重（README 指定 R50-ViT-B_16），放到：
   - `model/vit_checkpoint/imagenet21k/imagenet21k_R50+ViT-B_16.npz`
3. 准备 `data/` 后运行：
   - `python preprocessing.py`
4. 开始训练：
   - `cd CSANet`
   - `python train.py`
5. 测试：
   - `python test.py`

### 6.1 默认关键超参数（`train.py`）

- `max_epochs=40`
- `batch_size=16`
- `base_lr=0.001`
- `img_size=224`
- `num_classes=5`
- 优化器：SGD(momentum=0.9, weight_decay=1e-4)
- 损失：`0.5 * CrossEntropy + 0.5 * DiceLoss`

### 6.2 训练期间评估与保存

- 在 `trainer.py` 中，epoch > 10 后每 5 个 epoch 做一次体数据验证（`vol_inference`）。
- 若 `avg_dice` 提升则保存 `best_model.pth`。

## 7. 给你一个“U-Net 对照版”理解图（文字）

- U-Net：`2D slice -> encoder -> decoder`
- CSA-Net：`(prev, center, next)`
  -> 三路 encoder 特征
  -> 三路注意力融合（prev↔center, next↔center, center↔center）
  -> ViT token encoder
  -> decoder + skip
  -> center slice 分割结果

你可以把它理解成：

- U-Net 主要用局部卷积上下文；
- CSA-Net 在卷积特征上显式引入“前后切片”的全局依赖，再交给 Transformer 编码，增强 2.5D 感受野。
