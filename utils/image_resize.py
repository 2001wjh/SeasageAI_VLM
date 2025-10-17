import os
from pathlib import Path
from PIL import Image

# 设置目录
raw_dir = Path("/home/xd/MLLM/wjh/data/raw")
resized_dir = Path("/home/xd/MLLM/wjh/data/resized")
resized_dir.mkdir(parents=True, exist_ok=True)

# 支持的图像格式
image_extensions = {".jpg", ".jpeg", ".png"}

# 处理函数：等比例缩放 + padding 到 448x448
def resize_with_padding(image: Image.Image, target_size=448):
    image = image.convert("RGB")
    original_size = image.size
    ratio = float(target_size) / max(original_size)
    new_size = tuple([int(x * ratio) for x in original_size])
    
    image_resized = image.resize(new_size, Image.BILINEAR)
    new_image = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    paste_position = ((target_size - new_size[0]) // 2, (target_size - new_size[1]) // 2)
    new_image.paste(image_resized, paste_position)
    
    return new_image

# 批量处理
for img_path in raw_dir.iterdir():
    if img_path.suffix.lower() in image_extensions:
        try:
            image = Image.open(img_path)
            processed = resize_with_padding(image, 448)
            
            save_path = resized_dir / img_path.name  # 文件名不变
            processed.save(save_path)

            print(f"✅ {img_path.name} -> 保存成功")
        except Exception as e:
            print(f"❌ 处理失败 {img_path.name}: {e}")
