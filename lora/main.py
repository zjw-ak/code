from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = r"C:\Users\admin\Desktop\Lora\deepseekr1-1.5b"
tokenizer = AutoTokenizer.from_pretrained(model_name)

import json
from data_prepare import samples 
with open("datasets.jsonl", "w", encoding="utf-8") as f:
    for s in samples:
        json_line = json.dumps(s, ensure_ascii=False)
        f.write(json_line + "\n")
    else:
        print("✅ prepare data finished")

from datasets import load_dataset

dataset = load_dataset(path="json", data_files={"train": "datasets.jsonl"}, split="train")
print("📊 数据总量: ", len(dataset))

train_test_split = dataset.train_test_split(test_size=0.1)
train_dataset = train_test_split["train"]
eval_dataset = train_test_split["test"]

print(f"📚 训练集长度: {len(train_dataset)}")
print(f"🧪 测试集长度: {len(eval_dataset)}")
print("------✅ 完成训练数据的准备工作--------")

def tokenizer_function(many_samples):
    texts = [f"{prompt}\n{completion}" for prompt, completion in
             zip(many_samples["prompt"], many_samples["completion"])]
    tokens = tokenizer(texts, truncation=True, max_length=512, padding="max_length")
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_train_dataset = train_dataset.map(tokenizer_function, batched=True)
tokenized_eval_dataset = eval_dataset.map(tokenizer_function, batched=True)

print("----✅ 完成tokenize----")
print("🔍 查看一个分词后样本:", tokenized_train_dataset[0])

from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(load_in_8bit=True)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    device_map="auto"
)
print("------✅ 已经完成量化模型的加载--------")

from peft import get_peft_model, LoraConfig, TaskType

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
print("----✅ lora微调设置完毕----")

from transformers import TrainingArguments, Trainer

training_args = TrainingArguments(
    output_dir="./finetuned_models",
    num_train_epochs=10,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    fp16=True,
    logging_steps=10,
    save_steps=100,
    eval_strategy="steps",
    eval_steps=10,
    learning_rate=3e-5,
    logging_dir="./logs",
    run_name="deepseek-r1-distill-finetune"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train_dataset,
    eval_dataset=tokenized_eval_dataset
)

print("----✅ 训练参数设置完毕------")
print("----🚀 开始训练------")
trainer.train()
print("----🚀 结束训练------")

# lora模型的保存
save_path = "./saved_models"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print("---lora模型已经保存-------")

# 保存全量模型
final_save_path = "./final_saved_path"

from peft import PeftModel
base_model = AutoModelForCausalLM.from_pretrained(model_name)
model = PeftModel.from_pretrained(base_model, save_path)
model = model.merge_and_unload()

model.save_pretrained(final_save_path)
tokenizer.save_pretrained(final_save_path)

print("---全量模型保存成功-------")