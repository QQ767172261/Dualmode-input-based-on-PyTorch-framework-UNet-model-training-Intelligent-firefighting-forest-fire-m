
红外可见光多模态火点检测数据集 
多模态配对的可见光-红外火点分割数据集
1300余对可见光-红外配对图像，且按照mask图方式标注图像中火点位置，800MB数据量
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1dfdfb16346a4f9ea2657de8b894dc97.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/27f0a8c0054047658ab7f014382e9501.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0467092923114b37b64f750fe9a674de.png)
 **配对的可见光-红外火点分割数据集** 【仅作参考】

| 项目 | 描述 |
|------|------|
| **数据集名称** | 配对可见光-红外火点分割数据集（Visible-Infrared Fire Segmentation Dataset） |
| **数据类型** | 双模态图像对（Visible + Infrared） + 像素级二值掩膜（Mask） |
| **图像对数量** | **1,300+ 对**（每对包含1张可见光图 + 1张红外图） |
| **总文件数量** | 约 3,900 个文件（1,300 可见光 + 1,300 红外 + 1,300 掩膜） |
| **数据总量** | ≈ **800 MB** |
| **图像分辨率** | 多为 640×480 或 1024×768（具体依采集设备而定） |
| **标注方式** | 像素级二值掩膜（PNG 格式）<br>• 白色（255）：火点区域<br>• 黑色（0）：背景 |
| **标注内容** | 火焰、明火、燃烧区域（不包括烟雾或余烬，除非伴随可见火焰） |
| **场景覆盖** | 森林火灾、建筑火灾、实验室燃烧实验、野外火堆等 |
| **光照条件** | 包含白天、夜间、低照度、强反光、烟雾遮挡等复杂环境 |
| **配准情况** | 可见光与红外图像已空间对齐（像素级对齐或经标定校正） |
| **适用任务** | • 火点语义分割<br>• 多模态融合检测<br>• 红外辅助可见光增强<br>• 早期火灾预警系统 |
| **格式兼容性** | 支持主流深度学习框架（PyTorch/TensorFlow），可转换为 COCO、YOLO-seg、Cityscapes 等格式 |
| **典型应用领域** | 智慧消防、森林防火监控、无人机巡检、安防预警、多光谱感知研究 |

> ✅ 该数据集特别适合研究 **跨模态特征融合** 与 **低可见度下火点鲁棒检测** 问题。

 **配对的可见光-红外火点分割数据集** 的详细训练代码示例，基于 PyTorch 框架，并 U-Net 或其他类似的语义分割模型进行训练。将采用双模态输入方式来提升模型性能。

### 项目结构

```bash
fire_segmentation/
├── dataset.py               # 数据集加载与预处理
├── train.py                 # 主训练脚本
├── model.py                 # 定义分割模型（如U-Net）
├── predict_demo.py          # 推理演示
└── data/
    ├── visible/             # 可见光图像
    ├── infrared/            # 红外图像
    └── masks/               # 对应的二值掩膜
```

### 1. 数据集加载与预处理 `dataset.py`

```python
# dataset.py
import os
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import torchvision.transforms as transforms

class FireSegmentationDataset(Dataset):
    def __init__(self, visible_dir, infrared_dir, mask_dir, transform=None):
        self.visible_images = sorted([os.path.join(visible_dir, img) for img in os.listdir(visible_dir)])
        self.infrared_images = sorted([os.path.join(infrared_dir, img) for img in os.listdir(infrared_dir)])
        self.masks = sorted([os.path.join(mask_dir, mask) for mask in os.listdir(mask_dir)])
        assert len(self.visible_images) == len(self.infrared_images) == len(self.masks), "Mismatched number of images and masks"
        self.transform = transform

    def __len__(self):
        return len(self.visible_images)

    def __getitem__(self, idx):
        visible_img_path = self.visible_images[idx]
        infrared_img_path = self.infrared_images[idx]
        mask_path = self.masks[idx]

        visible_image = Image.open(visible_img_path).convert("RGB")
        infrared_image = Image.open(infrared_img_path).convert("L")  # Infrared image is grayscale
        mask = Image.open(mask_path).convert("L")

        if self.transform:
            visible_image = self.transform(visible_image)
            infrared_image = self.transform(infrared_image)
            mask = transforms.ToTensor()(mask) > 0.5  # Convert to binary mask

        return {'visible': visible_image, 'infrared': infrared_image, 'mask': mask}

def get_loader(visible_dir, infrared_dir, mask_dir, batch_size=8, num_workers=4):
    transform = transforms.Compose([
        transforms.Resize((256, 256)),  # Resize images to a fixed size
        transforms.ToTensor(),
    ])
    
    dataset = FireSegmentationDataset(visible_dir, infrared_dir, mask_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    return loader
```

### 2. 分割模型定义 `model.py`

```python
# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        # Define your UNet architecture here
        # This is a simplified example
        self.encoder_visible = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.encoder_infrared = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid()  # Output is a probability map
        )

    def forward(self, x_visible, x_infrared):
        x_visible = self.encoder_visible(x_visible)
        x_infrared = self.encoder_infrared(x_infrared)
        x = torch.cat([x_visible, x_infrared], dim=1)  # Concatenate along channel dimension
        x = self.decoder(x)
        return x

def get_model():
    model = UNet()
    return model
```

### 3. 主训练脚本 `train.py`

```python
# train.py
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from model import get_model
from dataset import get_loader

def train(model, dataloader, optimizer, criterion, device, epochs=50):
    writer = SummaryWriter('runs/fire_segmentation_experiment')
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for i, sample in enumerate(dataloader):
            visible = sample['visible'].to(device)
            infrared = sample['infrared'].to(device)
            mask = sample['mask'].to(device)

            optimizer.zero_grad()
            output = model(visible, infrared)
            loss = criterion(output, mask.float())
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            if i % 10 == 9:  # Print every 10 batches
                print(f'Epoch [{epoch+1}/{epochs}], Batch [{i+1}/{len(dataloader)}], Loss: {loss.item():.4f}')
        
        avg_loss = epoch_loss / len(dataloader)
        print(f'Epoch [{epoch+1}/{epochs}], Average Loss: {avg_loss:.4f}')
        writer.add_scalar('Training Loss', avg_loss, epoch)

    torch.save(model.state_dict(), 'fire_segmentation_model.pth')

if __name__ == '__main__':
    visible_dir = 'data/visible'
    infrared_dir = 'data/infrared'
    mask_dir = 'data/masks'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = get_model().to(device)
    dataloader = get_loader(visible_dir, infrared_dir, mask_dir)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()

    train(model, dataloader, optimizer, criterion, device)
```

### 4. 推理演示 `predict_demo.py`

```python
# predict_demo.py
from model import get_model
from dataset import FireSegmentationDataset, transforms
import torch
from PIL import Image
import matplotlib.pyplot as plt

def main():
    model = get_model()
    model.load_state_dict(torch.load('fire_segmentation_model.pth'))
    model.eval()

    visible_img_path = 'data/visible/sample.jpg'
    infrared_img_path = 'data/infrared/sample.jpg'

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    visible_image = Image.open(visible_img_path).convert("RGB")
    infrared_image = Image.open(infrared_img_path).convert("L")

    visible_tensor = transform(visible_image).unsqueeze(0)
    infrared_tensor = transform(infrared_image).unsqueeze(0)

    with torch.no_grad():
        output = model(visible_tensor, infrared_tensor)
        output = (output > 0.5).float()

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(visible_image)
    plt.title('Visible Image')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(infrared_image, cmap='gray')
    plt.title('Infrared Image')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(output.squeeze().cpu().numpy(), cmap='gray')
    plt.title('Predicted Mask')
    plt.axis('off')

    plt.show()

if __name__ == '__main__':
    main()
```


