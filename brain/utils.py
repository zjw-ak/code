import re
import time
import requests
import nltk
from datetime import datetime, timedelta
from pathlib import Path
from PyPDF2 import PdfReader
from docx import Document
from config import config, log_stage

# 下载nltk分词数据（首次运行自动下载）
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# 文件格式白名单
ALLOWED_EXTENSIONS = {'txt', 'pdf', 'docx'}

def allowed_file(filename: str) -> bool:
    """校验文件格式"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def read_file_content(file_path: str) -> str:
    """读取不同格式文件内容"""
    try:
        file_path = Path(file_path)
        ext = file_path.suffix.lower()[1:]
        
        if ext == 'txt':
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        
        elif ext == 'pdf':
            reader = PdfReader(file_path)
            content = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    content.append(text)
            return '\n'.join(content)
        
        elif ext == 'docx':
            doc = Document(file_path)
            content = [para.text for para in doc.paragraphs if para.text]
            return '\n'.join(content)
        
        else:
            raise ValueError(f"不支持的文件格式：{ext}")
    except Exception as e:
        log_stage("读取文件失败", str(e))
        raise e

def split_text_to_chunks(text: str, chunk_size: int = 500, overlap: int = 200) -> list:
    """文本切片（带重叠）"""
    try:
        # 清理空白字符
        text = re.sub(r'\s+', ' ', text).strip()
        if not text:
            return []
        
        # 按句子分词
        sentences = nltk.sent_tokenize(text)
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            # 超过chunk_size则切分
            if current_length + sentence_length > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                # 保留重叠部分
                current_chunk = current_chunk[-overlap//20:]  # 按句子数重叠
                current_length = sum(len(s) for s in current_chunk)
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        # 添加最后一个切片
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        log_stage("文本切片", f"切分完成，共{len(chunks)}个切片")
        return chunks
    except Exception as e:
        log_stage("文本切片失败", str(e))
        raise e

def summarize_chunk(chunk: str) -> str:
    """生成切片摘要（调用DeepSeek）"""
    try:
        if len(chunk) < 50:
            return chunk[:50]
        
        prompt = f"请用一句话总结以下内容（不超过50字）：\n{chunk}"
        response = call_deepseek_api(prompt, temperature=0.1)
        summary = response["choices"][0]["message"]["content"].strip()
        log_stage("生成切片摘要", f"摘要：{summary[:30]}...")
        return summary[:50]  # 限制长度
    except Exception as e:
        log_stage("生成摘要失败", str(e))
        return chunk[:50]

def summarize_memories(memories: list) -> str:
    """生成记忆摘要"""
    try:
        if not memories:
            return "无相关记忆"
        
        memory_texts = []
        for mem in memories[:3]:  # 最多取3条
            if mem["memory_type"] == "scene":
                memory_texts.append(f"用户：{mem['user_input']}，AI：{mem['ai_response']}")
            else:
                memory_texts.append(f"知识库：{mem['content_summary']}")
        
        prompt = f"请总结以下记忆内容（不超过100字）：\n{chr(10).join(memory_texts)}"
        response = call_deepseek_api(prompt, temperature=0.1)
        summary = response["choices"][0]["message"]["content"].strip()
        return summary[:100]
    except Exception as e:
        log_stage("生成记忆摘要失败", str(e))
        return "无相关记忆"

def calculate_decay_weight(original_weight: float, create_time: datetime) -> tuple:
    """计算权重衰减（艾宾浩斯曲线简化版）"""
    try:
        # 计算创建时间到现在的小时数
        hours_passed = (datetime.now() - create_time).total_seconds() / 3600
        # 衰减公式：weight = original * (1 - decay_rate)^hours
        decay_factor = (1 - config.MEMORY_DECAY_RATE) ** hours_passed
        new_weight = max(original_weight * decay_factor, 0.0)
        # 判断是否遗忘
        is_forgotten = new_weight < config.MEMORY_FORGOT_THRESHOLD
        log_stage("权重衰减计算", f"原始权重：{original_weight:.2f} → 新权重：{new_weight:.2f}，遗忘：{is_forgotten}")
        return new_weight, is_forgotten
    except Exception as e:
        log_stage("权重衰减计算失败", str(e))
        return original_weight, False

def call_deepseek_api(prompt: str, memory_summary: str = "", temperature: float = 0.3) -> dict:
    """调用DeepSeek API"""
    try:
        # 构建消息
        messages = [
            {"role": "system", "content": "你是一个智能助手，结合用户记忆回答问题"},
            {"role": "user", "content": prompt}
        ]
        
        # 添加记忆摘要
        if memory_summary and memory_summary != "无相关记忆":
            messages.insert(1, {"role": "system", "content": f"用户记忆：{memory_summary}"})
        
        # 调用API
        headers = {
            "Authorization": f"Bearer {config.DEEPSEEK_API_KEY}",
            "Content-Type": "application/json"
        }
        data = {
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 2048
        }
        print("DeepSeek请求消息：", messages)
        
        response = requests.post(config.DEEPSEEK_API_URL, headers=headers, json=data, timeout=30)
        response.raise_for_status()  # 抛出HTTP错误
        result = response.json()
        log_stage("调用DeepSeek API", "成功返回结果")
        return result
    except requests.exceptions.RequestException as e:
        log_stage("DeepSeek API调用失败", str(e))
        # 降级返回
        return {
            "choices": [{"message": {"content": f"API调用失败：{str(e)}"}}]
        }
    except Exception as e:
        log_stage("DeepSeek API处理失败", str(e))
        return {
            "choices": [{"message": {"content": f"处理失败：{str(e)}"}}]
        }