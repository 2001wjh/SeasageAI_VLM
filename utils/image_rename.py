import os

# 设置目标文件夹路径
dataset_dir = os.path.join(os.path.dirname(__file__), 'dataset')

# 支持的图片扩展名
target_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff']

def rename_images(root_dir):
    for root, _, files in os.walk(root_dir):
        for filename in files:
            name, ext = os.path.splitext(filename)
            if ext.lower() in target_exts:
                if '_俯视图' in name:
                    new_name = name.replace('_俯视图', '') + ext
                    src = os.path.join(root, filename)
                    dst = os.path.join(root, new_name)
                    # 避免重名覆盖
                    if not os.path.exists(dst):
                        os.rename(src, dst)
                        print(f"重命名: {filename} -> {new_name}")
                    else:
                        print(f"跳过（目标已存在）: {new_name}")

def main():
    rename_images(dataset_dir)

if __name__ == '__main__':
    main() 