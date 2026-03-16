import os
from dotenv import load_dotenv
from pathlib import Path

# 加载环境变量
load_dotenv()

# 项目根目录
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# 日志工具
def log_stage(stage: str, msg: str):
    """打印带时间戳的日志"""
    from datetime import datetime
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{stage}] {msg}")

# 配置类
class Config:
    # MySQL配置
    MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
    MYSQL_PORT = int(os.getenv("MYSQL_PORT", 3306))
    MYSQL_USER = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "123456")
    MYSQL_DB = os.getenv("MYSQL_DB", "brain_like_system")
    
    # 模型配置
    BGE_MODEL_PATH = os.getenv("BGE_MODEL_PATH", r"C:\Users\admin\Desktop\BAAI\bge-m3")  # 本地BGE-M3模型路径
    VECTOR_QUANTIZE = os.getenv("VECTOR_QUANTIZE", "True") == "True"  # 向量量化
    
    # 记忆权重配置
    MEMORY_INIT_WEIGHT = float(os.getenv("MEMORY_INIT_WEIGHT", 1.0))  # 初始权重
    MEMORY_MAX_WEIGHT = float(os.getenv("MEMORY_MAX_WEIGHT", 1.5))    # 最大权重
    MEMORY_DECAY_RATE = float(os.getenv("MEMORY_DECAY_RATE", 0.05))    # 衰减率（每小时）
    MEMORY_FORGOT_THRESHOLD = float(os.getenv("MEMORY_FORGOT_THRESHOLD", 0.05))  # 遗忘阈值
    
    # DeepSeek API配置
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-f13deb03ef5d44d49e75b34b28bcdfef")
    DEEPSEEK_API_URL = os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com/v1/chat/completions")

# 全局配置实例
config = Config()