import torch
import logging
from transformers import AutoModelForCausalLM, AutoTokenizer

# ===================== 配置区域（仅修改这里） =====================
# 【直接使用脚本1保存好的量化模型】
MODEL_PATH = "./deepseek-1.5b-4bit-nf4"
# ===================== 配置结束 =====================

# 日志配置
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("推理工具")

def load_quantized_model():
    """直接加载已保存的量化模型，无需量化配置"""
    try:
        logger.info("正在加载【已量化】模型...")
        
        # ✅ 核心：直接加载，无quantization_config，永久可用
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16
        )
        
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model.eval()
        logger.info("✅ 模型加载完成！（已量化，无需重复处理）")
        return model, tokenizer

    except Exception as e:
        logger.error(f"❌ 模型加载失败：{str(e)}", exc_info=True)
        raise

@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=256):
    """推理生成函数"""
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
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ===================== 主程序 =====================
if __name__ == "__main__":
    # 加载模型
    model, tokenizer = load_quantized_model()
    
    # 测试对话
    prompt = "请介绍人工智能的发展历程"
    response = generate(model, tokenizer, prompt)
    
    # 输出结果
    print("\n" + "="*80)
    print(f"输入：{prompt}")
    print("="*80)
    print(f"输出：{response}")