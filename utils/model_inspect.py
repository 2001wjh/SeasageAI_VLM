from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from modelscope import snapshot_download, AutoTokenizer
from qwen_vl_utils import process_vision_info
import torch

# default: Load the model on the available device(s)
# 在modelscope上下载Qwen2.5-VL模型到本地目录下
model_dir = snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct", cache_dir="../", revision="master")

# 使用Transformers加载模型权重
tokenizer = AutoTokenizer.from_pretrained("../Qwen/Qwen2.5-VL-3B-Instruct/", use_fast=False, trust_remote_code=True)
processor = AutoProcessor.from_pretrained("../Qwen/Qwen2.5-VL-3B-Instruct")

# 设置pad_token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "../Qwen/Qwen2.5-VL-3B-Instruct/", 
    device_map="auto", 
    torch_dtype=torch.bfloat16, 
    trust_remote_code=True,
)

# print(model)

# ====== 打印模型结构（全部模块） ======
print('\n==== 模型所有模块（含vision/text等）全路径及类型如下：====')
for name, module in model.named_modules():
    print(f"{name} -> {module.__class__.__name__}")

# ====== 仅筛选vision/visual模块名，便于查找视觉相关层 ======
print('\n==== 视觉相关模块（含vision/visual关键字）如下：====')
for name, module in model.named_modules():
    if 'vision' in name.lower() or 'visual' in name.lower():
        print(f"{name} -> {module.__class__.__name__}")

# ====== 所有Linear层（适合LoRA的目标模块）全名 ======
print('\n==== 所有 Linear 层名如下（可LoRA化）：====')
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        print(name)

# ====== 打印模型的基本信息 ======
print('\n==== 模型基本信息：====')
print(f"模型类型: {type(model).__name__}")
print(f"模型配置: {model.config}")

# ====== 打印模型参数数量 ======
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\n可训练参数总量: {count_parameters(model):,} 个参数")


# # default processer
# processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

# # The default range for the number of visual tokens per image in the model is 4-16384.
# # You can set min_pixels and max_pixels according to your needs, such as a token range of 256-1280, to balance performance and cost.
# # min_pixels = 256*28*28
# # max_pixels = 1280*28*28
# # processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", min_pixels=min_pixels, max_pixels=max_pixels)

# messages = [
#     {
#         "role": "user",
#         "content": [
#             {
#                 "type": "image",
#                 "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
#             },
#             {"type": "text", "text": "Describe this image."},
#         ],
#     }
# ]

# # Preparation for inference
# text = processor.apply_chat_template(
#     messages, tokenize=False, add_generation_prompt=True
# )
# image_inputs, video_inputs = process_vision_info(messages)
# inputs = processor(
#     text=[text],
#     images=image_inputs,
#     videos=video_inputs,
#     padding=True,
#     return_tensors="pt",
# )
# inputs = inputs.to("cuda")

# # Inference: Generation of the output
# generated_ids = model.generate(**inputs, max_new_tokens=1024)
# generated_ids_trimmed = [
#     out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
# ]
# output_text = processor.batch_decode(
#     generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
# )
# print(output_text)
