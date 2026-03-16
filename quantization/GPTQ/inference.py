import torch
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
from auto_gptq import AutoGPTQForCausalLM

# ===================== 基础配置 =====================
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("GPTQ-Infer")
MODEL_PATH = "./deepseek-1.5b-gptq-4bit"

# ===================== 加载模型（可靠性拉满） =====================
def load_gptq_model():
    try:
        model = AutoGPTQForCausalLM.from_quantized(
            MODEL_PATH,
            device_map="auto",
            trust_remote_code=True,
            use_safetensors=True,
            inject_fused_attention=False,  # 关闭易报错参数
            torch_dtype=torch.float16
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model.eval()
        logger.info("✅ GPTQ模型加载成功！")
        return model, tokenizer
    except Exception as e:
        logger.error(f"❌ 模型加载失败: {str(e)}")
        raise

# ===================== 推理函数（工业标准） =====================
@torch.no_grad()
def generate(model, tokenizer, prompt: str, max_new_tokens=150):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.pad_token_id,
        do_sample=True
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ===================== 测试 =====================
if __name__ == "__main__":
    model, tokenizer = load_gptq_model()
    prompt = "请介绍人工智能的发展历程"
    response = generate(model, tokenizer, prompt)
    print(f"\n输入：{prompt}")
    print(f"输出：{response}")