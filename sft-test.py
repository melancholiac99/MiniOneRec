import pandas as pd
import ast
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. 配置路径 (确认路径无误)
model_path = "./output/All_Beauty_SFT"  
csv_path = "./data/Amazon18/All_Beauty/train/All_Beauty_5_2016-10-2018-11.csv"  

print("正在探测双卡环境，并自动分配模型权重，请稍候...")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# 2. 核心改动：device_map="auto"
# 它会自动拉取你两张 48G 显卡的信息，并把模型层（Layers）均匀切分铺到两张卡上
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto", 
    trust_remote_code=True
).eval()

# 打印一下底层是怎么分卡的，让你心里有数
print("模型切分情况 (Device Map):", model.hf_device_map)

print("\n读取测试数据...")
df = pd.read_csv(csv_path).head(5) 

print("\n" + "="*50)
print("开始双卡 SFT 效果验证")
print("="*50)

for index, row in df.iterrows():
    history_sids = ast.literal_eval(row['history_item_sid'])
    target_sid = row['item_sid']
    
    # history_str = " ".join(history_sids)
    
    # # ⚠️ 这里的格式必须和你 SFT 训练时的 prompt 完全一致
    # prompt_text = f"User History: {history_str} \nNext Item:"
    
    # messages = [
    #     {"role": "user", "content": prompt_text}
    # ]
    # text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    # # inputs 放进 model.device（通常是第一张卡，然后数据会在模型前向传播时自动跨卡流转）
    # inputs = tokenizer([text], return_tensors="pt").to(model.device)

    # ================= 核心替换区域 =================
    # 1. 注意这里是用 ", "（逗号加空格）拼接，而不是之前的纯空格
    history_str = ", ".join(history_sids) 
    
    # 2. 一字不差地还原 instruction 头部
    instruction = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nCan you predict the next possible item that the user may expect?\n\n"
    
    # 3. 还原 input 句子 (来自 get_history)
    input_text = f"The user has interacted with items {history_str} in chronological order. Can you predict the next possible item that the user may expect?"
    
    # 4. 拼装成经典 Alpaca 格式 (也就是代码里 self.generate_prompt 默认干的事)
    full_prompt = f"{instruction}### Input:\n{input_text}\n\n### Response:\n"
    
    # 5. 直接 tokenize，千万别用 apply_chat_template！
    inputs = tokenizer([full_prompt], return_tensors="pt").to(model.device)
    # ===============================================
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=15, 
            do_sample=False, 
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_ids = outputs[0][inputs.input_ids.shape[1]:]
    result = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    
    print(f"\n[测试样例 {index + 1}]")
    print(f"用户历史 SID: {history_str}")
    print(f"模型预测 (Predict): {result}")
    print(f"标准答案 (Target) : {target_sid}")
    
    if result == target_sid:
        print("✅ 结果: 完全命中！")
    else:
        print("❌ 结果: 未命中 (关注格式是否为 <a_x><b_y><c_z> 即可)")

print("\n" + "="*50)