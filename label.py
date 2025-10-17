import os
import time
import base64
import openai
import pandas as pd
from PIL import Image
from tqdm import tqdm
from dotenv import load_dotenv, find_dotenv

os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897"
_ = load_dotenv(find_dotenv())
MODEL = "gemini-2.0-flash"

class GeminiVLGenerator:
    def __init__(self, model):
        self.model = model
        # 这里换成你实际的API Key初始化方式
        self.client = openai.OpenAI()
        
    def image_to_base64(self, image_path):
        with open(image_path, "rb") as img_f:
            image_data = base64.b64encode(img_f.read()).decode("utf-8")
        return image_data

    def ask_gemini(self, image_path, system_prompt, user_prompt, max_tokens=4000, max_retries=3):
        image_data = self.image_to_base64(image_path)
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_data}"
                        }
                    }
                ]
            }
        ]
        
        for attempt in range(max_retries):
            try:
                print(f"  API call attempt {attempt + 1}...")
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    timeout=60.0
                )
                
                print(response)
                # 检查response是否为None
                if response is None:
                    raise Exception("API returned None response")
                
                # 检查response是否有choices
                if not hasattr(response, 'choices') or not response.choices:
                    raise Exception("API response has no choices")
                
                # 检查第一个choice是否有message
                if not hasattr(response.choices[0], 'message') or response.choices[0].message is None:
                    raise Exception("API response choice has no message")
                
                # 检查message是否有content
                if not hasattr(response.choices[0].message, 'content') or response.choices[0].message.content is None:
                    raise Exception("API response message has no content")
                
                print(f"  ✓ API call successful!")
                return response.choices[0].message.content
                
            except Exception as e:
                error_msg = str(e)
                print(f"  ✗ Attempt {attempt + 1} failed: {error_msg}")
                
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 5
                    print(f"  Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                else:
                    print(f"  All {max_retries} attempts failed")
                    return f"ERROR: Failed to process after {max_retries} attempts: {error_msg}"

def load_class_definitions(class_def_file):
    """
    加载舰艇类别定义文件
    """
    try:
        df = pd.read_excel(class_def_file)
        # 假设第一列是舰艇级别，第二列是类别定义
        class_dict = {}
        for _, row in df.iterrows():
            ship_class = row.iloc[0]  # 第一列
            class_definition = row.iloc[1]  # 第二列
            class_dict[ship_class] = class_definition
        return class_dict
    except Exception as e:
        print(f"Error loading class definitions: {e}")
        return {}

def extract_ship_class_from_filename(filename):
    """
    从文件名中提取舰艇类别
    文件名格式：尼米兹级航母_001.jpg
    """
    basename = os.path.splitext(filename)[0]  # 去掉扩展名
    if '_' in basename:
        ship_class = basename.split('_')[0]  # 取下划线前的部分
        return ship_class
    return basename  # 如果没有下划线，返回整个文件名

def load_prompts(prompts_dir, ship_class):
    """
    根据舰艇大类从对应目录加载提示词
    """
    prompts = {}
    
    # 获取舰艇大类
    category = get_ship_class_category(ship_class)
    category_dir = os.path.join(prompts_dir, category)
    
    # 读取caption.txt
    caption_file = os.path.join(category_dir, "caption.txt")
    if os.path.exists(caption_file):
        with open(caption_file, 'r', encoding='utf-8') as f:
            prompts['caption'] = f.read().strip()
    else:
        # 如果文件不存在，使用默认提示词
        prompts['caption'] = "你是一个专业的舰船图像描述专家，请用专业术语描述图片内容。"
    
    # 读取attribute.txt
    attr_file = os.path.join(category_dir, "attribute.txt")
    if os.path.exists(attr_file) and os.path.getsize(attr_file) > 0:
        with open(attr_file, 'r', encoding='utf-8') as f:
            prompts['attr'] = f.read().strip()
    else:
        # 如果文件不存在或为空，使用默认提示词
        prompts['attr'] = "你是舰船特征属性专家，请用问答形式提取图片中舰船的主要特征属性。"
    
    # 读取choice.txt（保持原有逻辑，从根目录读取）
    choice_file = os.path.join(prompts_dir, "choice.txt")
    if os.path.exists(choice_file) and os.path.getsize(choice_file) > 0:
        with open(choice_file, 'r', encoding='utf-8') as f:
            prompts['choice'] = f.read().strip()
    else:
        # 如果文件不存在或为空，使用默认提示词
        prompts['choice'] = "你是舰船类型判断专家，请以单项选择题形式提出一个关于舰船类别的问题，并给出标准答案。"
    
    return prompts

def parse_qa_pair(text):
    """
    解析问答对文本，提取问题和答案
    格式：
    问题：<问题内容>
    答案：<答案内容>
    """
    try:
        # 按行分割
        lines = text.strip().split('\n')
        question = None
        answer = None
        
        for line in lines:
            line = line.strip()
            if line.startswith('问题：'):
                question = line[3:].strip()
            elif line.startswith('答案：'):
                answer = line[3:].strip()
        
        if question and answer:
            return question, answer
        else:
            print(f"Warning: Failed to parse QA pair from text: {text}")
            return None, None
    except Exception as e:
        print(f"Error parsing QA pair: {e}")
        return None, None

def get_ship_class_category(ship_class):
    """
    根据舰艇级别名称判断其所属大类（航母/两栖攻击舰/驱护舰）
    """
    if "航母" in ship_class:
        return "航母"
    elif "两栖" in ship_class or ship_class in ["日向级护卫舰", "出云级直升机护卫舰"]:
        return "两栖攻击舰"
    elif "驱逐舰" in ship_class or "护卫舰" in ship_class:
        return "驱护舰"
    return "驱护舰"  # 默认归类为驱护舰

def get_available_classes():
    """
    从choices.txt中获取所有可用的舰艇级别
    文件格式：
    【航母】
    尼米兹级航母
    福特级航母
    ...
    【两栖攻击舰】
    美国美利坚级两栖攻击舰
    ...
    【驱护舰】
    美国阿利伯克Ⅰ型驱逐舰
    ...
    """
    choices_file = os.path.join("data", "prompts", "choice.txt")
    available_classes = []
    is_collecting = False
    
    try:
        with open(choices_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                # 跳过空行
                if not line:
                    continue
                    
                # 检查是否是类别标题行
                if line.startswith('【') and line.endswith('】'):
                    # 如果遇到【可用舰艇级别】之前的标题，跳过
                    if "可用舰艇级别" in line:
                        is_collecting = True
                    # 如果遇到【输出要求】之后的标题，停止收集
                    elif "输出要求" in line:
                        is_collecting = False
                    continue
                
                # 在收集模式下，且不是标题行时，添加舰艇级别
                if is_collecting and not line.startswith('【') and not line.endswith('】'):
                    available_classes.append(line)
                    
        return available_classes
    except Exception as e:
        print(f"Error reading choice file: {e}")
        return []

def generate_choice_question(ship_class, class_definition):
    """
    生成选择题，从所有可用级别中随机选择3个作为错误选项
    """
    # 获取所有可用舰艇级别
    available_classes = get_available_classes()
    if not available_classes:
        return None, None
    
    # 移除当前舰艇级别
    available_classes = [c for c in available_classes if c != ship_class]
    
    # 随机选择3个其他级别
    import random
    other_classes = random.sample(available_classes, min(3, len(available_classes)))
    
    # 构建选项
    options = [ship_class] + other_classes
    random.shuffle(options)
    
    # 构建问题
    question = f"根据图片中舰艇的特征，这是一艘什么级别的舰艇？\n"
    for i, option in enumerate(options):
        question += f"{chr(65+i)}. {option}\n"
    
    # 找到正确答案的选项
    answer = chr(65 + options.index(ship_class))
    
    return question.strip(), answer

def main(image_folder, output_csv, prompts_dir="data/prompts", class_def_file="data/dataset/class_definition.xlsx"):
    # 图片路径列表
    image_list = [os.path.join(image_folder, fname) for fname in os.listdir(image_folder) if fname.lower().endswith((".jpg", ".jpeg", ".png"))]
    print(f"Found {len(image_list)} images.")

    # 初始化模型
    generator = GeminiVLGenerator(model=MODEL)

    # 从文件加载类别定义
    class_definitions = load_class_definitions(class_def_file)
    
    # 检查是否存在中间结果文件，如果存在则从断点继续
    caption_csv = output_csv.replace(".csv", "-caption.csv")
    attr_csv = output_csv.replace(".csv", "-attribute.csv")
    choice_csv = output_csv.replace(".csv", "-choice.csv")
    
    # 保存所有结果
    rows_caption = []
    rows_attr = []
    rows_choice = []
    
    # 检查已处理的文件
    processed_images = set()
    if os.path.exists(caption_csv):
        existing_df = pd.read_csv(caption_csv)
        processed_images.update(existing_df['image_path'].tolist())
        rows_caption = existing_df.to_dict('records')
        print(f"Found {len(processed_images)} already processed images, continuing from where we left off...")
    
    if os.path.exists(attr_csv):
        existing_df = pd.read_csv(attr_csv)
        rows_attr = existing_df.to_dict('records')
    
    if os.path.exists(choice_csv):
        existing_df = pd.read_csv(choice_csv)
        rows_choice = existing_df.to_dict('records')

    # 过滤掉已处理的图片
    remaining_images = [img for img in image_list if img not in processed_images]
    print(f"Processing {len(remaining_images)} remaining images...")

    for i, img_path in enumerate(tqdm(remaining_images)):
        print(f"\nProcessing image {i+1}/{len(remaining_images)}: {os.path.basename(img_path)}")
        
        # 从文件名提取舰艇类别
        filename = os.path.basename(img_path)
        ship_class = extract_ship_class_from_filename(filename)
        
        # 根据舰艇类别加载对应的提示词
        prompts = load_prompts(prompts_dir, ship_class)
        
        # 获取类别定义
        class_definition = class_definitions.get(ship_class, "未找到该类别的定义")
        
        # 替换caption提示词中的占位符
        sys_caption = prompts['caption'].replace('{ship_class}', ship_class).replace('{class_definition}', class_definition)
        user_caption = "请严格按照上述格式要求分析这张军舰图片，按照Description、ClassDefinition、VisualExplanation三个部分依次输出，不要添加任何其他内容。"
        
        sys_attr = prompts['attr']
        user_attr = "请严格按照上述要求，针对图片中的舰船特征属性生成一个问答对，确保问题具体明确，答案准确详细，格式为：问题：[具体问题] 答案：[详细答案]"

        # 生成选择题
        question, answer = generate_choice_question(ship_class, class_definition)
        if question and answer:
            rows_choice.append({
                "image_path": img_path,
                "ship_class": ship_class,
                "question": question,
                "answer": answer
            })
        else:
            print(f"  Warning: Failed to generate choice question for {img_path}")
            rows_choice.append({
                "image_path": img_path,
                "ship_class": ship_class,
                "question": "生成失败",
                "answer": "生成失败"
            })

        # 图像解释
        print("  Processing caption task...")
        caption = generator.ask_gemini(img_path, sys_caption, user_caption)
        rows_caption.append({"image_path": img_path, "ship_class": ship_class, "caption": caption})

        # 特征属性问答
        print("  Processing attribute task...")
        attr_qa = generator.ask_gemini(img_path, sys_attr, user_attr)
        # 解析问答对
        question, answer = parse_qa_pair(attr_qa)
        if question and answer:
            rows_attr.append({
                "image_path": img_path, 
                "ship_class": ship_class, 
                "question": question, 
                "answer": answer
            })
        else:
            print(f"  Warning: Failed to parse QA pair for {img_path}")
            rows_attr.append({
                "image_path": img_path, 
                "ship_class": ship_class, 
                "question": "解析失败", 
                "answer": attr_qa
            })

        # 每处理5张图片保存一次中间结果
        if (i + 1) % 5 == 0:
            print(f"  Saving intermediate results after {i + 1} images...")
            pd.DataFrame(rows_caption).to_csv(caption_csv, index=False)
            pd.DataFrame(rows_attr).to_csv(attr_csv, index=False)
            pd.DataFrame(rows_choice).to_csv(choice_csv, index=False)

    # 保存最终结果到CSV
    df_caption = pd.DataFrame(rows_caption)
    df_caption.to_csv(caption_csv, index=False)

    df_attr = pd.DataFrame(rows_attr)
    df_attr.to_csv(attr_csv, index=False)

    df_choice = pd.DataFrame(rows_choice)
    df_choice.to_csv(choice_csv, index=False)

    print("All results saved.")

if __name__ == "__main__":
    # 你可以修改以下路径
    image_folder = "/home/xd/MLLM/wjh/data/images/resized"
    output_csv = "/home/xd/MLLM/wjh/data/dataset/vessel-2025.csv"
    prompts_dir = "/home/xd/MLLM/wjh/data/prompts"
    class_def_file = "/home/xd/MLLM/wjh/data/dataset/class_definition.xlsx"
    main(image_folder, output_csv, prompts_dir, class_def_file)
