import os
import time
import base64
import openai
import pandas as pd
from PIL import Image
from dotenv import load_dotenv, find_dotenv

# 设置代理
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897"
_ = load_dotenv(find_dotenv())


class GeminiVLGenerator:
    def __init__(self, model, api_key=None):
        self.model = model
        self.client = openai.OpenAI()
        
    def test_connection(self):
        """测试API连接是否正常"""
        try:
            print("Testing API connection...")
            test_response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10,
                timeout=30.0
            )
            if test_response and test_response.choices:
                print("✓ API connection successful!")
                return True
            else:
                print("✗ API connection failed: No valid response")
                return False
        except Exception as e:
            print(f"✗ API connection failed: {str(e)}")
            return False
        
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
    """加载舰艇类别定义文件"""
    try:
        df = pd.read_excel(class_def_file)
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
    """从文件名中提取舰艇类别"""
    basename = os.path.splitext(filename)[0]
    if '_' in basename:
        ship_class = basename.split('_')[0]
        return ship_class
    return basename


def load_prompts(prompts_dir):
    """从prompts目录加载三种类型的提示词"""
    prompts = {}
    
    # 读取captions.txt
    caption_file = os.path.join(prompts_dir, "caption.txt")
    if os.path.exists(caption_file):
        with open(caption_file, 'r', encoding='utf-8') as f:
            prompts['caption'] = f.read().strip()
    else:
        prompts['caption'] = "你是一个专业的舰船图像描述专家，请用一句话描述图片内容。"

    print(prompts['caption'])
    
    # 读取attributes.txt
    attr_file = os.path.join(prompts_dir, "attribute.txt")
    if os.path.exists(attr_file) and os.path.getsize(attr_file) > 0:
        with open(attr_file, 'r', encoding='utf-8') as f:
            prompts['attr'] = f.read().strip()
    else:
        prompts['attr'] = "你是舰船特征属性专家，请用问答形式提取图片中舰船的主要特征属性。"
    print(prompts['attr'])

    # 读取choices.txt
    choice_file = os.path.join(prompts_dir, "choice.txt")
    if os.path.exists(choice_file) and os.path.getsize(choice_file) > 0:
        with open(choice_file, 'r', encoding='utf-8') as f:
            prompts['choice'] = f.read().strip()
    else:
        prompts['choice'] = "你是舰船类型判断专家，请以单项选择题形式提出一个关于舰船类别的问题，并给出标准答案。"
    print(prompts['choice'])
    return prompts


def test_single_image(image_path, prompts_dir="data/prompts", class_def_file="data/dataset/class_definition.xlsx"):
    """测试单张图片的处理结果"""
    
    print("="*80)
    print("🚢 SINGLE IMAGE TESTING")
    print("="*80)
    
    # 检查图片是否存在
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    print(f"📷 Testing image: {os.path.basename(image_path)}")
    print(f"📁 Image path: {image_path}")
    
    # 初始化模型
    generator = GeminiVLGenerator(model="gemini-2.0-flash")
    
    # 测试API连接
    print("\n🔗 Testing API connection...")
    if not generator.test_connection():
        print("❌ API connection failed. Cannot proceed.")
        return
    
    # 加载数据
    print("\n📚 Loading data...")
    prompts = load_prompts(prompts_dir)
    class_definitions = load_class_definitions(class_def_file)
    
    print(f"✓ Loaded {len(class_definitions)} class definitions")
    print(f"✓ Loaded prompts: {list(prompts.keys())}")
    
    # 从文件名提取舰艇类别
    filename = os.path.basename(image_path)
    ship_class = extract_ship_class_from_filename(filename)
    class_definition = class_definitions.get(ship_class, "未找到该类别的定义")
    
    print(f"\n🏷️  Extracted ship class: '{ship_class}'")
    if class_definition != "未找到该类别的定义":
        print(f"✓ Found class definition (length: {len(class_definition)} chars)")
        print(f"📝 Definition preview: {class_definition[:100]}...")
    else:
        print(f"❌ No class definition found for '{ship_class}'")
    
    print("\n" + "="*80)
    print("🚀 STARTING PROCESSING...")
    print("="*80)
    
    # 测试三个任务
    results = {}
    
    # 1. Caption任务
    print("\n📖 Task 1: CAPTION")
    print("-" * 40)
    sys_caption = prompts['caption'].replace('{ship_class}', ship_class).replace('{class_definition}', class_definition)
    user_caption = "请严格按照上述格式要求分析这张军舰图片，按照Description、ClassDefinition、VisualExplanation三个部分依次输出，不要添加任何其他内容。"
    
    print("System prompt preview:")
    print(sys_caption[:200] + "..." if len(sys_caption) > 200 else sys_caption)
    print(f"\nUser prompt: {user_caption}")
    
    caption_result = generator.ask_gemini(image_path, sys_caption, user_caption)
    results['caption'] = caption_result
    
    print(f"\n📝 Caption Result:")
    print("-" * 40)
    print(caption_result)
    
    # 2. Attribute任务
    print("\n\n🔍 Task 2: ATTRIBUTE")
    print("-" * 40)
    sys_attr = prompts['attr'].replace('{ship_class}', ship_class).replace('{class_definition}', class_definition)
    user_attr = "请严格按照上述要求，针对图片中的舰船特征属性生成一个问答对，确保问题具体明确，答案准确详细，格式为：问题：[具体问题] 答案：[详细答案]"
    
    attr_result = generator.ask_gemini(image_path, sys_attr, user_attr)
    results['attribute'] = attr_result
    
    print(f"\n📝 Attribute Result:")
    print("-" * 40)
    print(attr_result)
    
    # 3. Choice任务
    print("\n\n❓ Task 3: CHOICE")
    print("-" * 40)
    sys_choice = prompts['choice'].replace('{ship_class}', ship_class).replace('{class_definition}', class_definition)
    user_choice = "请严格按照上述要求，为这张图片生成一道关于舰船类别的单项选择题，包含4个选项，并明确标出正确答案，格式为：问题：[题目及选项] 答案：[正确选项]"
    
    choice_result = generator.ask_gemini(image_path, sys_choice, user_choice)
    results['choice'] = choice_result
    
    print(f"\n📝 Choice Result:")
    print("-" * 40)
    print(choice_result)
    
    # 保存结果到文件
    output_file = f"test_result_{ship_class}_{int(time.time())}.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"测试图片: {image_path}\n")
        f.write(f"舰艇类别: {ship_class}\n")
        f.write(f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("\n" + "="*80 + "\n")
        
        f.write("Caption结果:\n")
        f.write("-" * 40 + "\n")
        f.write(results['caption'] + "\n\n")
        
        f.write("Attribute结果:\n")
        f.write("-" * 40 + "\n")
        f.write(results['attribute'] + "\n\n")
        
        f.write("Choice结果:\n")
        f.write("-" * 40 + "\n")
        f.write(results['choice'] + "\n")
    
    print(f"\n\n💾 Results saved to: {output_file}")
    print("\n" + "="*80)
    print("✅ TESTING COMPLETED SUCCESSFULLY!")
    print("="*80)


if __name__ == "__main__":
    # 配置测试参数
    test_image = "/home/xd/MLLM/wjh/data/images/resized/尼米兹级航母_001.jpg"  # 修改为你要测试的图片路径
    prompts_dir = "/home/xd/MLLM/wjh/data/prompts"
    class_def_file = "/home/xd/MLLM/wjh/data/dataset/class_definition.xlsx"
    
    # 运行测试
    test_single_image(test_image, prompts_dir, class_def_file) 