import torch
import pandas as pd
from datasets import Dataset
from qwen_vl_utils import process_vision_info
from sklearn.model_selection import train_test_split
from modelscope import snapshot_download, AutoTokenizer
from swanlab.integration.transformers import SwanLabCallback
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
)
import swanlab
import json
import os
import re

PARAMETER = "7B"

def process_func(example):
    """
    将数据集进行预处理
    """
    MAX_LENGTH = 32768
    input_ids, attention_mask, labels = [], [], []
    conversation = example["conversations"]
    input_content = conversation[0]["value"]
    output_content = conversation[1]["value"]
    file_path = input_content.split("<|vision_start|>")[1].split("<|vision_end|>")[0]  # 获取图像路径
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": f"{file_path}",
                    "resized_height": 448,
                    "resized_width": 448,
                },
                {"type": "text", "text": "请从专家的角度识别图像中的舰艇:"},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )  # 获取文本
    image_inputs, video_inputs = process_vision_info(messages)  # 获取数据（预处理过）
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = {key: value.tolist() for key, value in inputs.items()} #tensor -> list,为了方便拼接
    instruction = inputs

    response = tokenizer(f"{output_content}", add_special_tokens=False)


    input_ids = (
            instruction["input_ids"][0] + response["input_ids"] + [tokenizer.pad_token_id]
    )

    attention_mask = instruction["attention_mask"][0] + response["attention_mask"] + [1]
    labels = (
            [-100] * len(instruction["input_ids"][0])
            + response["input_ids"]
            + [tokenizer.pad_token_id]
    )
    if len(input_ids) > MAX_LENGTH:  # 做一个截断
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]

    input_ids = torch.tensor(input_ids)
    attention_mask = torch.tensor(attention_mask)
    labels = torch.tensor(labels)
    inputs['pixel_values'] = torch.tensor(inputs['pixel_values'])
    inputs['image_grid_thw'] = torch.tensor(inputs['image_grid_thw']).squeeze(0)  #由（1,h,w)变换为（h,w）
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels,
            "pixel_values": inputs['pixel_values'], "image_grid_thw": inputs['image_grid_thw']}


def predict(messages, model):
    """
    使用模型进行推理预测
    """
    # 准备推理
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")

    # 生成输出
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=8192)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
    
    return output_text[0]


# 在modelscope上下载Qwen2.5-VL模型到本地目录下
model_dir = snapshot_download(f"Qwen/Qwen2.5-VL-{PARAMETER}-Instruct", cache_dir="./", revision="master")

# 使用Transformers加载模型权重
tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, trust_remote_code=True)
processor = AutoProcessor.from_pretrained(model_dir)

# 设置pad_token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_dir, 
    device_map="auto", 
    torch_dtype=torch.bfloat16, 
    trust_remote_code=True,
)
model.enable_input_require_grads()  # 开启梯度检查点时，要执行该方法

# 处理数据集：读取caption.json文件
json_path = "/home/xd/MLLM/wjh/data/train_data/caption.json"
with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"总共有 {len(data)} 条对话数据")
print(f"数据集前3条样本：")
for i in range(min(3, len(data))):
    print(f"样本 {i+1}:")
    print(f"  ID: {data[i]['id']}")
    print(f"  用户问题: {data[i]['conversations'][0]['value'][:100]}...")
    print(f"  助手回答: {data[i]['conversations'][1]['value'][:100]}...")
    print()

# 检查图片路径是否存在
missing_images = []
valid_data = []

for item in data:
    user_content = item["conversations"][0]["value"]
    # 提取图片路径
    image_pattern = r'<\|vision_start\|>(.*?)<\|vision_end\|>'
    image_match = re.search(image_pattern, user_content)
    
    if image_match:
        image_path = image_match.group(1)
        if os.path.exists(image_path):
            valid_data.append(item)
        else:
            missing_images.append(image_path)
    else:
        print(f"警告：样本 {item['id']} 中未找到图片路径")

if missing_images:
    print(f"警告：发现 {len(missing_images)} 个不存在的图片文件")
    print("前5个缺失文件：", missing_images[:5])

print(f"过滤后剩余 {len(valid_data)} 条有效数据")

# 拆分训练集和测试集
train_data, test_data = train_test_split(valid_data, test_size=0.2, random_state=42)

print(f"训练集: {len(train_data)} 条数据")
print(f"测试集: {len(test_data)} 条数据")

# 转换为Dataset格式
train_dataset = Dataset.from_list(train_data)
test_dataset = Dataset.from_list(test_data)

# 应用预处理函数
train_dataset = train_dataset.map(process_func, remove_columns=train_dataset.column_names)
test_processed = test_dataset.map(process_func, remove_columns=test_dataset.column_names)

# 配置LoRA - 只针对模态连接层进行微调
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["visual.merger.mlp.0", "visual.merger.mlp.2"],  # 只微调模态连接层
    inference_mode=False,  # 训练模式
    r=8,  # 适中的Lora秩
    lora_alpha=16,  # Lora alpha
    lora_dropout=0.1,  # dropout
    bias="none",
)

# 获取LoRA模型
peft_model = get_peft_model(model, config)

print("LoRA配置信息:")
print(f"目标模块: {config.target_modules}")
print(f"可训练参数数量: {peft_model.get_nb_trainable_parameters()}")

# 配置训练参数
args = TrainingArguments(
    output_dir=f"./output/Qwen2.5-VL-{PARAMETER}-Instruct-ft-stage1",
    per_device_train_batch_size=1,  # 小batch size
    gradient_accumulation_steps=8,  # 梯度累积
    logging_steps=5,
    logging_first_step=True,
    num_train_epochs=1,  # 适中的训练轮数
    save_steps=50,
    learning_rate=1e-5,  # 适中的学习率
    save_on_each_node=True,
    gradient_checkpointing=True,
    report_to="none",
    warmup_steps=20,
    weight_decay=0.01,
)

# 设置SwanLab回调
swanlab_callback = SwanLabCallback(
    project="Qwen2.5-VL-finetune",
    experiment_name=f"qwen2.5-vl-{PARAMETER}-fintune-stage1",
    config={
        "model": f"https://modelscope.cn/models/Qwen/Qwen2.5-VL-{PARAMETER}-Instruct",
        "dataset": "caption.json",
        "prompt": "请从专家的角度识别图像中的舰艇:",
        "task": "vessel identification with modal fusion training",
        "train_data_number": len(train_data),
        "test_data_number": len(test_data),
        "target_modules": config.target_modules,
        "lora_rank": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
    },
)

# 配置Trainer
trainer = Trainer(
    model=peft_model,
    args=args,
    train_dataset=train_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
    callbacks=[swanlab_callback],
)

# 开启模型训练
trainer.train()

# ====================测试模式===================
print("开始测试模式...")

# 配置测试参数
val_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["visual.merger.mlp.0", "visual.merger.mlp.2"],
    inference_mode=True,  # 推理模式
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
)

# 获取最后一个checkpoint路径
output_dir = f"./output/Qwen2.5-VL-{PARAMETER}-Instruct-ft-stage1"
checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
if checkpoints:
    latest_checkpoint = max(checkpoints, key=lambda x: int(x.split("-")[1]))
    checkpoint_path = os.path.join(output_dir, latest_checkpoint)
    print(f"使用checkpoint: {checkpoint_path}")
else:
    checkpoint_path = output_dir
    print(f"使用最终模型: {checkpoint_path}")

# 获取测试模型
val_peft_model = PeftModel.from_pretrained(model, model_id=checkpoint_path, config=val_config)

test_image_list = []
# 选择前5个测试样本进行预测
for i, item in enumerate(test_data[:5]):
    user_content = item["conversations"][0]["value"]
    assistant_content = item["conversations"][1]["value"]
    
    # 提取图片路径和问题文本
    image_pattern = r'<\|vision_start\|>(.*?)<\|vision_end\|>'
    image_match = re.search(image_pattern, user_content)
    image_path = image_match.group(1)
    text_question = re.sub(image_pattern, '', user_content).strip()
    
    messages = [{
        "role": "user", 
        "content": [
            {
                "type": "image", 
                "image": image_path
            },
            {
                "type": "text",
                "text": "请从专家的角度识别图像中的舰艇:"
            }
        ]
    }]
    
    
    response = predict(messages, val_peft_model)
    messages.append({"role": "assistant", "content": f"{response}"})
    print(messages[-1])

    test_image_list.append(swanlab.Image(image_path, caption=response))

swanlab.log({"Prediction": test_image_list})

# 在Jupyter Notebook中运行时要停止SwanLab记录，需要调用swanlab.finish()
swanlab.finish() 