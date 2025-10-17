# 🚢 Qwen2.5-VL 舰船识别微调项目

基于Qwen2.5-VL多模态大模型的舰船识别与描述任务微调项目。本项目专注于通过LoRA技术对模态连接层进行精准微调，提升模型在舰船识别领域的专业能力。

## 📋 项目概述

### 微调目的

- **专业舰船识别**：训练模型准确识别不同类型的舰船（航母、驱护舰、两栖攻击舰等）
- **专家级描述能力**：生成专业、详细的舰船特征描述
- **模态融合优化**：通过只微调模态连接层，提升视觉-语言理解能力
- **参数高效训练**：使用LoRA技术，在保持模型性能的同时大幅减少训练成本

### 技术特点

- 🎯 **精准微调**：只针对 `visual.merger.mlp.0`和 `visual.merger.mlp.2`模态连接层
- 💡 **智能数据处理**：支持对话格式数据集，自动解析图片路径和文本内容
- 📊 **实验跟踪**：集成SwanLab进行训练过程监控和结果可视化
- 🔧 **灵活配置**：支持多种舰船类别的专门化提示词

## 🚀 快速开始

### 环境要求

```bash
Python >= 3.8
PyTorch >= 2.0
transformers >= 4.37.0
peft >= 0.8.0
qwen-vl-utils
swanlab
modelscope
scikit-learn
pandas
```

### 安装依赖

```bash
pip install torch transformers peft qwen-vl-utils swanlab modelscope scikit-learn pandas
```

### 运行训练

```bash
cd /home/xd/MLLM/wjh
python train_vessel_qwen2.5_vl.py
```

### 单张图片测试

```bash
python utils/test_single_image.py
```

## 📁 项目结构

```
wjh/
├── README.md                           # 项目说明文档
├── train_vessel_qwen2.5_vl.py         # 主训练脚本
├── label.py                           # 数据标注和处理脚本
├── csv2json.py                        # CSV到JSON格式转换工具
│
├── data/                              # 数据目录
│   ├── train_data/
│   │   └── caption.json               # 训练数据集（对话格式）
│   ├── dataset/                       # 原始数据集
│   ├── images/                        # 图片数据
│   ├── prompts/                       # 分类提示词
│   │   ├── choice.txt                 # 选择题提示词
│   │   ├── 航母/                      # 航母专用提示词
│   │   ├── 驱护舰/                    # 驱护舰专用提示词
│   │   └── 两栖攻击舰/                # 两栖攻击舰专用提示词
│   └── model_config.txt               # 模型配置信息
│
├── utils/                             # 工具脚本
│   ├── model_inspect.py               # 模型结构检查工具
│   ├── test_single_image.py           # 单图测试脚本
│   ├── image_resize.py                # 图片尺寸调整工具
│   └── image_rename.py                # 图片重命名工具
│
├── output/                            # 训练输出目录
│   └── Qwen2.5-VL-3B-vessel-modal-fusion/  # 微调模型保存路径
│
├── Qwen/                              # 预训练模型目录
│   └── Qwen2.5-VL-3B-Instruct/       # 下载的基础模型
│
└── ._____temp/                        # 临时文件目录
```

## 🔧 核心功能

### 1. 数据处理

- **格式转换**：`csv2json.py` - 将CSV格式数据转换为对话格式JSON
- **智能解析**：自动从对话数据中提取图片路径和问题文本
- **数据验证**：检查图片文件存在性，过滤无效数据

### 2. 模型微调

- **LoRA配置**：
  ```python
  target_modules=["visual.merger.mlp.0", "visual.merger.mlp.2"]
  r=16, lora_alpha=32, lora_dropout=0.1
  ```
- **训练参数**：
  - batch_size=1, gradient_accumulation_steps=8
  - learning_rate=1e-4, num_epochs=3
  - 梯度检查点，混合精度训练

### 3. 实验跟踪

- **SwanLab集成**：实时监控训练过程
- **可视化结果**：测试图片预测结果展示
- **参数记录**：完整的实验配置和结果记录

## 📊 数据集格式

### 输入格式（caption.json）

```json
[
  {
    "id": "identity_1",
    "conversations": [
      {
        "from": "user",
        "value": "请从专家的角度识别图像中的舰艇: <|vision_start|>/path/to/image.jpg<|vision_end|>"
      },
      {
        "from": "assistant",
        "value": "这是一艘尼米兹级航母，因为..."
      }
    ]
  }
]
```

### 支持的舰船类别

- 🛳️ **航母**：尼米兹级、福特级等
- ⚓ **驱护舰**：阿利伯克级、提康德罗加级等
- 🚁 **两栖攻击舰**：黄蜂级、美国级等

## 🎯 训练策略

### 模态连接层微调优势

1. **参数效率**：只微调关键的视觉-语言连接层
2. **避免过拟合**：保持预训练知识，专注提升多模态理解
3. **资源节约**：显著降低显存需求和训练时间
4. **效果显著**：针对性提升舰船识别的多模态融合能力

### 训练流程

1. **数据预处理**：解析对话格式，提取图片和文本
2. **模型加载**：下载Qwen2.5-VL-3B-Instruct基础模型
3. **LoRA配置**：设置模态连接层微调参数
4. **训练执行**：使用自定义数据整理器进行训练
5. **测试评估**：在测试集上验证微调效果

## 📈 实验结果

训练完成后，模型将能够：

- 准确识别舰船类型和型号
- 生成专业的舰船特征描述
- 理解舰船的关键视觉特征
- 提供专家级的分析和判断

## 🛠️ 工具脚本

### 图片处理

```bash
# 调整图片尺寸
python utils/image_resize.py

# 重命名图片文件
python utils/image_rename.py
```

### 模型检查

```bash
# 查看模型结构
python utils/model_inspect.py
```

### 单图测试

```bash
# 测试单张图片
python utils/test_single_image.py
```

## 📝 注意事项

1. **显存要求**：建议使用24GB以上显存的GPU
2. **数据路径**：确保图片路径正确，避免文件缺失
3. **模型下载**：首次运行会自动下载Qwen2.5-VL模型
4. **实验跟踪**：需要配置SwanLab账户进行实验记录

## 🤝 贡献指南

欢迎提交Issue和Pull Request来改进项目！

## 📄 许可证

本项目遵循MIT许可证。

## 🔗 相关链接

- [Qwen2.5-VL官方文档](https://github.com/QwenLM/Qwen2.5-VL)
- [ModelScope模型库](https://modelscope.cn/models/Qwen/Qwen2.5-VL-3B-Instruct)
- [SwanLab实验跟踪](https://swanlab.cn/)
