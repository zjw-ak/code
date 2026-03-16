import os
import logging
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)

# ===================== 配置区域（仅修改这里） =====================
# 原始模型路径
ORIGIN_MODEL_PATH = r"C:\Users\admin\Desktop\Lora\deepseekr1-1.5b"
# 量化后模型保存路径（永久使用）
SAVED_QUANT_MODEL_PATH = "./deepseek-1.5b-4bit-nf4"
# ===================== 配置结束 =====================

# 日志配置
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger("量化保存工具")

# 动态量化核心配置（LLM工业标准：4bit NF4）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

def quantize_and_save_model():
    try:
        # 1. 检查环境
        if not os.path.exists(ORIGIN_MODEL_PATH):
            raise ValueError(f"原始模型不存在：{ORIGIN_MODEL_PATH}")
        if not torch.cuda.is_available():
            raise RuntimeError("必须使用NVIDIA GPU进行量化")

        # 2. 加载Tokenizer
        logger.info("加载Tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            ORIGIN_MODEL_PATH,
            trust_remote_code=True
        )
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        # 3. 加载模型 + 自动动态量化
        logger.info("加载模型并执行4bit动态量化...")
        model = AutoModelForCausalLM.from_pretrained(
            ORIGIN_MODEL_PATH,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        )

        # 4. 永久保存量化模型（核心）
        logger.info(f"开始保存量化模型到：{SAVED_QUANT_MODEL_PATH}")
        os.makedirs(SAVED_QUANT_MODEL_PATH, exist_ok=True)
        model.save_pretrained(SAVED_QUANT_MODEL_PATH, safe_serialization=True)
        tokenizer.save_pretrained(SAVED_QUANT_MODEL_PATH)

        logger.info("="*60)
        logger.info("✅ 量化完成！模型已永久保存！")
        logger.info(f"✅ 保存路径：{SAVED_QUANT_MODEL_PATH}")
        logger.info("✅ 后续可直接加载，无需再次量化！")
        logger.info("="*60)

    except Exception as e:
        logger.error(f"❌ 量化失败：{str(e)}", exc_info=True)

if __name__ == "__main__":
    quantize_and_save_model()