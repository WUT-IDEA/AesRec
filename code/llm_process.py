#大模型评分
import os
from openai import OpenAI

def get_outfit_items(outfit_file, test_mode=True):
    outfits = {}
    count = 0
    with open(outfit_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) == 2:
                outfit_id = parts[0]
                if os.path.exists(f"results-qwen-vl-max-new/{outfit_id}.txt"):
                    print(f"套装 {outfit_id} 已经评分过，跳过")
                    continue
                items = parts[1].split(';')
                outfits[outfit_id] = items
                count += 1
                if test_mode and count >= 10000:  
                    break
    return outfits

def get_item_description_from_mapped(mapped_items_file, item_id):

    with open(mapped_items_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.rstrip('\n').split(',', 3)
            if len(parts) < 4:
                continue
            if parts[0] == item_id:
                return parts[3]
    return None

def get_item_image_url(mapped_items_file, item_id):
    with open(mapped_items_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.rstrip('\n').split(',', 3)
            if len(parts) < 3:
                continue
            if parts[0] == item_id:
                return parts[2]
    return None

def evaluate_outfit(client, items, descriptions, image_urls, prompt_instruction):
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": prompt_instruction}]
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": "请为图中服装评分。"}]
        }
    ]

    for image_url, description, item_id in zip(image_urls, descriptions, items):
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"服装编号: {item_id}\n{description}"
                },
                {
                    "type": "image_url",
                    "image_url": {"url": image_url}
                }
            ]
        })

    try:
        completion = client.chat.completions.create(
            model="qwen-vl-max",
            messages=messages,
            temperature=0.5,
            n=1,
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"评分过程中出现错误: {str(e)}")
        return None

def _extract_scored_item_ids(result_text, expected_item_ids):

    present = set()
    text = result_text if result_text else ""
    for iid in expected_item_ids:
        if iid in text:
            present.add(iid)
    missing = [iid for iid in expected_item_ids if iid not in present]
    return present, missing

def main(test_mode=True):
    # 初始化OpenAI客户端
    client = OpenAI(
        api_key="",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

    # 读取提示词
    with open("prompt-10.txt", "r", encoding="utf-8") as file:
        prompt_instruction = file.read()

    # 获取所有套装信息
    outfits = get_outfit_items("Outfit_data.txt", test_mode)
    
    if not outfits:
        if test_mode:
            print("没有新的套装需要评分，或者前5个套装都已经评分过")
        else:
            print("没有新的套装需要评分")
        return

    print(f"当前运行模式: {'测试模式' if test_mode else '完整模式'}")
    print(f"需要处理的套装数量: {len(outfits)}")

    # 处理每个套装
    for outfit_id, items in outfits.items():
        print(f"正在处理套装 {outfit_id}")

        descriptions = []
        image_urls = []
        valid_items = []
        for item_id in items:
            desc = get_item_description_from_mapped("Item_data.txt", item_id)
            img_url = get_item_image_url("Item_data.txt", item_id)
            if desc and img_url:
                descriptions.append(desc)
                image_urls.append(img_url)
                valid_items.append(item_id)
            else:
                if not desc:
                    print(f"警告：找不到商品 {item_id} 的描述(title)")
                if not img_url:
                    print(f"警告：找不到商品 {item_id} 的图片URL")

        if not valid_items:
            print(f"错误：套装 {outfit_id} 没有有效的商品")
            continue

        result = evaluate_outfit(client, valid_items, descriptions, image_urls, prompt_instruction)
        
        if result:
            with open(f"results-qwen-vl-max-new/{outfit_id}.txt", "w", encoding="utf-8") as f:
                f.write(result)
            print(f"套装 {outfit_id} 评分完成")

            present, missing = _extract_scored_item_ids(result, valid_items)
            if missing:
                missing_log = "missing_outfits.txt"
                os.makedirs(os.path.dirname(missing_log), exist_ok=True)
                with open(missing_log, "a", encoding="utf-8") as mf:
                    mf.write(f"{outfit_id}," + ";".join(missing) + "\n")
                    mf.flush()

                print(f"警告：套装 {outfit_id} 评分不完整，缺失 {len(missing)} 个单品，已记录到 {missing_log}")
            else:
                print(f"套装 {outfit_id} 所有 {len(valid_items)} 个单品均已在结果中出现")
        else:
            print(f"套装 {outfit_id} 评分失败")
            failed_log = "failed_outfits.txt"
            failed_dir = os.path.dirname(failed_log)
            if failed_dir:
                os.makedirs(failed_dir, exist_ok=True)
            with open(failed_log, "a", encoding="utf-8") as f:
                f.write(f"{outfit_id}\n")
                f.flush()

if __name__ == "__main__":
    if not os.path.exists("results-qwen-vl-max-new"):
        os.makedirs("results-qwen-vl-max-new")
    main(test_mode=False)  