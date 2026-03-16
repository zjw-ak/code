import os
import re
import json
import wandb
import numpy as np
from typing import List, Dict
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig, TrainingArguments, Trainer,
    DataCollatorForLanguageModeling
)
from peft import get_peft_model, LoraConfig, TaskType, PeftModel
import torch
from tqdm import tqdm

# ===================== 1. 基础配置（可根据需求修改） =====================
MODEL_NAME = r"C:\Users\admin\Desktop\Lora\deepseekr1-1.5b"
MAX_LENGTH = 512  # 文本最大长度
TEST_SIZE = 0.1   # 测试集比例
WANDB_PROJECT = "deepseek-r1-finetune"  # wandb项目名
WANDB_RUN_NAME = "deepseek-r1-distill-finetune-v1"
OUTPUT_DIR = "./finetuned_models"
SAVE_PATH = "./saved_models"
FINAL_SAVE_PATH = "./final_saved_path"
LOGGING_DIR = "./logs"

# ===================== 2. 初始化wandb（实验监控） =====================
# 登录wandb（第一次运行会要求输入API Key，可从wandb官网获取）
wandb.login(anonymous="allow")  # 匿名模式（无需API Key），生产环境建议用API Key
wandb.init(
    project=WANDB_PROJECT,
    name=WANDB_RUN_NAME,
    config={
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "test_size": TEST_SIZE,
        "lora_r": 8,
        "learning_rate": 3e-5,
        "epochs": 10
    }
)

# ===================== 3. 数据集清洗（核心功能） =====================
def clean_dataset(samples: List[Dict]) -> List[Dict]:
    """
    数据集清洗函数：去除无效、重复、过长样本，保证数据质量
    """
    cleaned_samples = []
    seen_texts = set()  # 用于去重

    for idx, s in enumerate(tqdm(samples, desc="清洗数据集")):
        # 1. 过滤空值
        if not s.get("prompt") or not s.get("completion"):
            print(f"跳过空样本 {idx}")
            continue
        
        # 2. 去除首尾空白字符
        prompt = s["prompt"].strip()
        completion = s["completion"].strip()
        if len(prompt) < 5 or len(completion) < 5:  # 过滤过短文本
            print(f"跳过过短样本 {idx}")
            continue
        
        # 3. 去重（基于prompt+completion的拼接）
        text_key = prompt + completion
        if text_key in seen_texts:
            print(f"跳过重复样本 {idx}")
            continue
        seen_texts.add(text_key)
        
        # 4. 过滤含无效字符的文本（仅保留中文、英文、数字、常用标点）
        clean_pattern = re.compile(r'[^a-zA-Z0-9\u4e00-\u9fa5，。！？；：""''（）【】《》、\s]')
        prompt = clean_pattern.sub("", prompt)
        completion = clean_pattern.sub("", completion)
        
        # 5. 过滤过长文本（避免tokenize后超过max_length）
        combined_text = f"{prompt}\n{completion}"
        if len(combined_text) > MAX_LENGTH * 2:  # 字符数粗略预估token数
            print(f"跳过过长样本 {idx}")
            continue
        
        cleaned_samples.append({
            "prompt": prompt,
            "completion": completion
        })
    
    print(f"✅ 数据集清洗完成：原始{len(samples)}条 → 清洗后{len(cleaned_samples)}条")
    return cleaned_samples

# ===================== 4. 加载并预处理数据 =====================
# 加载原始样本（假设data_prepare.samples是原始数据列表）
from data_prepare import samples 

# 第一步：清洗数据集
cleaned_samples = clean_dataset(samples)

# 第二步：保存清洗后的数据集
with open("cleaned_datasets.jsonl", "w", encoding="utf-8") as f:
    for s in cleaned_samples:
        json_line = json.dumps(s, ensure_ascii=False)
        f.write(json_line + "\n")
print("✅ 清洗后的数据已保存为cleaned_datasets.jsonl")

# 第三步：加载数据集并拆分
dataset = load_dataset(path="json", data_files={"train": "cleaned_datasets.jsonl"}, split="train")
print("📊 清洗后数据总量: ", len(dataset))

train_test_split = dataset.train_test_split(test_size=TEST_SIZE)
train_dataset = train_test_split["train"]
eval_dataset = train_test_split["test"]

print(f"📚 训练集长度: {len(train_dataset)}")
print(f"🧪 测试集长度: {len(eval_dataset)}")
print("------✅ 完成训练数据的准备工作--------")

# ===================== 5. Tokenize函数（保持原有逻辑） =====================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# 补充：设置pad_token（避免部分模型无pad_token报错）
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def tokenizer_function(many_samples):
    texts = [f"{prompt}\n{completion}" for prompt, completion in
             zip(many_samples["prompt"], many_samples["completion"])]
    tokens = tokenizer(
        texts,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_tensors="pt"
    )
    tokens["labels"] = tokens["input_ids"].copy()
    # 补充：pad_token的label设为-100（避免计算损失）
    tokens["labels"] = torch.where(tokens["attention_mask"] == 0, -100, tokens["labels"])
    return tokens

# 批量tokenize
tokenized_train_dataset = train_dataset.map(
    tokenizer_function,
    batched=True,
    remove_columns=["prompt", "completion"]  # 移除无用列，节省内存
)
tokenized_eval_dataset = eval_dataset.map(
    tokenizer_function,
    batched=True,
    remove_columns=["prompt", "completion"]
)

print("----✅ 完成tokenize----")
print("🔍 查看一个分词后样本:", tokenized_train_dataset[0])

# ===================== 6. 加载量化模型 =====================
quantization_config = BitsAndBytesConfig(load_in_8bit=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quantization_config,
    device_map="auto",
    torch_dtype=torch.float16  # 加速训练
)
model.config.pad_token_id = tokenizer.pad_token_id  # 对齐pad_token
print("------✅ 已经完成量化模型的加载--------")

# ===================== 7. LoRA配置 =====================
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "v_proj"]  # 针对LLaMA/DeepSeek类模型的关键模块
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
print("----✅ lora微调设置完毕----")

# ===================== 8. 训练参数（含断点续训+wandb） =====================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=10,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    fp16=True,
    logging_steps=10,
    save_steps=100,
    eval_strategy="steps",
    eval_steps=50,  # 降低eval频率，避免训练过慢
    learning_rate=3e-5,
    logging_dir=LOGGING_DIR,
    run_name=WANDB_RUN_NAME,
    # ===== 断点续训核心配置 =====
    resume_from_checkpoint=True,  # 自动加载最近的检查点
    save_total_limit=5,  # 只保留最近5个检查点，节省磁盘
    load_best_model_at_end=True,  # 训练结束后加载最优模型
    metric_for_best_model="eval_loss",  # 以验证集损失为最优指标
    greater_is_better=False,  # 损失越小越好
    # ===== wandb核心配置 =====
    report_to="wandb",  # 自动将指标上传到wandb
    run_logging_dir=LOGGING_DIR,
)

# 数据收集器（优化损失计算）
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,  # 因果语言模型不需要掩码
)

# ===================== 9. 训练器（含容错处理） =====================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train_dataset,
    eval_dataset=tokenized_eval_dataset,
    data_collator=data_collator
)

print("----✅ 训练参数设置完毕------")
print("----🚀 开始训练------")

# 容错训练：捕获异常并保存当前进度
try:
    trainer.train()
except Exception as e:
    print(f"❌ 训练过程中出现异常: {e}")
    print("💾 尝试保存当前模型进度...")
    # 紧急保存LoRA模型
    model.save_pretrained(f"{SAVE_PATH}_emergency")
    tokenizer.save_pretrained(f"{SAVE_PATH}_emergency")
    wandb.finish(exit_code=1)  # 标记wandb实验失败
    raise e  # 重新抛出异常，方便调试
finally:
    wandb.finish()  # 确保wandb会话正常结束

print("----🚀 结束训练------")

# ===================== 10. 保存LoRA模型 =====================
os.makedirs(SAVE_PATH, exist_ok=True)
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print("---✅ LoRA模型已保存-------")

# ===================== 11. 合并并保存全量模型 =====================
os.makedirs(FINAL_SAVE_PATH, exist_ok=True)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype=torch.float16
)
model = PeftModel.from_pretrained(base_model, SAVE_PATH)
model = model.merge_and_unload()  # 合并LoRA权重到基础模型

model.save_pretrained(FINAL_SAVE_PATH)
tokenizer.save_pretrained(FINAL_SAVE_PATH)
print("---✅ 全量模型保存成功-------")

# ===================== 12. 训练后自动评估模型 =====================
def evaluate_model(model, tokenizer, eval_dataset, max_length=MAX_LENGTH):
    """
    自动评估模型效果：计算困惑度(Perplexity) + 生成示例文本
    """
    print("\n===== 开始模型自动评估 =====")
    model.eval()  # 切换到评估模式
    device = next(model.parameters()).device

    # 1. 计算困惑度（越低越好）
    eval_loss = trainer.evaluate()["eval_loss"]
    perplexity = np.exp(eval_loss)
    print(f"📈 验证集困惑度(Perplexity): {perplexity:.2f}")
    wandb.log({"final_perplexity": perplexity})  # 上传到wandb

    # 2. 生成示例文本（直观验证效果）
    sample_prompts = [
        eval_dataset[i]["prompt"] for i in range(min(3, len(eval_dataset)))
    ]
    print("\n📝 生成示例（输入→输出）:")
    for prompt in sample_prompts:
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_length
        ).to(device)
        
        # 生成配置（控制生成质量）
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"输入: {prompt[:50]}...")
        print(f"输出: {generated_text[len(prompt):].strip()}")
        print("-" * 50)

    # 3. 保存评估结果到本地
    eval_results = {
        "perplexity": float(perplexity),
        "eval_loss": float(eval_loss),
        "sample_prompts": sample_prompts,
        "sample_outputs": [
            tokenizer.decode(
                model.generate(
                    **tokenizer(p, return_tensors="pt").to(device),
                    max_new_tokens=100,
                    temperature=0.7
                )[0],
                skip_special_tokens=True
            ) for p in sample_prompts
        ]
    }
    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(eval_results, f, ensure_ascii=False, indent=2)
    print("✅ 评估结果已保存为eval_results.json")

# 执行评估
evaluate_model(model, tokenizer, eval_dataset)