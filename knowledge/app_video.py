# ======================== 基础模块导入 ========================
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_from_directory
import json
import os
import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from werkzeug.utils import secure_filename
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
import shutil
from flask_cors import CORS
import socket
import threading
from flask_socketio import SocketIO
# 图片处理核心模块
import fitz  # PyMuPDF
import base64
import io
import uuid
import re
# DOCX图片解析依赖
from docx import Document as DocxDocument
from docx.shared import Inches, Pt
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
import zipfile
from pathlib import Path
# 图片有效性验证
from PIL import Image
import logging
# hashlib用于浮动图片去重
import hashlib
# docx XML解析依赖
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
import xml.etree.ElementTree as ET
# 分词依赖（关键词匹配）
import jieba
from collections import Counter

# ======================== 日志配置 ========================
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s')
logger = logging.getLogger(__name__)

# ======================== 应用初始化 ========================
app = Flask(__name__)

# 1. 配置Flask-CORS
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://192.168.110.213:5173",
    "http://192.168.110.213:5174",
    "http://192.168.110.110:5174",
    "http://127.0.0.1:5174"
]
CORS(
    app,
    origins=ALLOWED_ORIGINS,
    supports_credentials=True
)

# 2. 初始化SocketIO
socketio = SocketIO(
    app,
    cors_allowed_origins=ALLOWED_ORIGINS,
    async_mode="eventlet"
)
# 配置最大上传文件大小（100MB）
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

# ======================== 常量定义 ========================
# 支持的视频格式（带点）
SUPPORTED_VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.wmv', '.flv', '.mkv', '.webm']
# 后端服务地址（用于生成媒体链接）
BACKEND_HOST = "http://192.168.110.110:5174"
# 图片大小限制（20MB）
MAX_IMG_SIZE = 20 * 1024 * 1024
# 有效图片类型
VALID_IMAGE_TYPES = {'image/png', 'image/jpeg', 'image/jpg', 'image/gif', 'image/bmp'}
# 占位符格式（带UUID）
PLACEHOLDER_PREFIX = "[IMG_PLACEHOLDER_"
PLACEHOLDER_SUFFIX = "]"
# 一级标题正则
LEVEL1_TITLE_PATTERN = re.compile(r'^#?\s*[一二三四五六七八九十]+、', re.MULTILINE)

# 关键词匹配相关配置
STOP_WORDS = {'的', '了', '是', '我', '你', '他', '她', '它', '在', '和', '有', '就', '不', '也', '都', '而', '及', '与', '或', '等', '于', '之', '这', '那', '此', '彼', '个', '件', '条', '本', '页', '章', '节'}
VECTOR_WEIGHT = 0.7    # 向量相似度权重
KEYWORD_WEIGHT = 0.3   # 关键词相似度权重
TOP_N_CANDIDATES = 10  # 向量检索候选数

# ======================== 目录配置 ========================
KNOWLEDGE_BASE_DIR = "./knowledge_base"
DOCUMENTS_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "documents")
IMAGES_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "images")
VIDEO_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "videos")
LINKS_FILE = os.path.join(KNOWLEDGE_BASE_DIR, "links.json")
chroma_persist_dir = "./chroma_db"
wenjian_dir = "./wenjian"

# ======================== 目录初始化 ========================
os.makedirs(DOCUMENTS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)
if not os.path.exists(LINKS_FILE):
    with open(LINKS_FILE, 'w', encoding='utf-8') as f:
        json.dump([], f, ensure_ascii=False)

# ======================== 全局变量声明 ========================
global vectorstore, retriever, rag_chain

# ======================== 工具函数：安全文件名 ========================
def safe_filename(filename):
    """安全处理文件名，保留扩展名和中文"""
    if not filename:
        return "unknown_file"
    # 移除危险字符，保留中文、字母、数字、点、下划线、短横线
    filename = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9._-]', '_', filename)
    # 避免连续下划线
    filename = re.sub(r'_+', '_', filename)
    # 避免文件名以点结尾
    if filename.endswith('.'):
        filename = filename[:-1] + '_'
    return filename

# ======================== 工具函数：图片有效性验证 ========================
def is_valid_image(img_bytes):
    """简化图片验证：仅校验文件头"""
    valid_headers = {
        b'\x89PNG\x0D\x0A\x1A\x0A',  # PNG
        b'\xFF\xD8\xFF',              # JPEG/JPG
        b'GIF87a', b'GIF89a',         # GIF
        b'BM'                         # BMP
    }
    return any(img_bytes.startswith(header) for header in valid_headers)

# ======================== 工具函数：生成唯一占位符 ========================
def generate_placeholder():
    """生成全局唯一的图片占位符"""
    return f"{PLACEHOLDER_PREFIX}{uuid.uuid4()}{PLACEHOLDER_SUFFIX}"

# ======================== 关键词相似度计算函数 ========================
def calculate_keyword_similarity(query_text, doc_text):
    """计算查询文本与文档分块的关键词相似度"""
    # 1. 分词+去停用词
    def tokenize(text):
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
        tokens = [word.strip() for word in jieba.lcut(text) if word.strip() and word not in STOP_WORDS]
        return tokens
    
    query_tokens = tokenize(query_text)
    doc_tokens = tokenize(doc_text)
    
    # 空值处理
    if not query_tokens or not doc_tokens:
        return 0.0
    
    # 2. 计算词频
    query_counter = Counter(query_tokens)
    doc_counter = Counter(doc_tokens)
    
    # 3. Jaccard相似度
    query_set = set(query_tokens)
    doc_set = set(doc_tokens)
    intersection = query_set & doc_set
    union = query_set | doc_set
    jaccard_sim = len(intersection) / len(union) if union else 0.0
    
    # 4. 词频匹配度
    total_query_freq = sum(query_counter[word] for word in query_counter)
    matched_freq = sum(doc_counter[word] for word in intersection)
    freq_sim = matched_freq / total_query_freq if total_query_freq else 0.0
    
    # 5. 组合相似度
    keyword_sim = (jaccard_sim * 0.6) + (freq_sim * 0.4)
    return min(keyword_sim, 1.0)

# ======================== 按一级标题分块函数 ========================
def split_by_level1_title(full_text, placeholder_map):
    """按一级标题分割文本，总标题前置"""
    # 强制确保placeholder_map是字典
    if not isinstance(placeholder_map, dict):
        logger.warning(f"⚠️ 分块时占位符映射不是字典，重置为空字典")
        placeholder_map = {}
    
    lines = [line.strip() for line in full_text.split('\n') if line.strip()]
    total_title = lines[0] if lines else "参与纽胤文化宫业务操作流程"
    logger.info(f"📌 提取总标题：{total_title}")
    
    # 查找一级标题
    title_matches = list(LEVEL1_TITLE_PATTERN.finditer(full_text))
    if not title_matches:
        logger.warning("⚠️ 未找到一级标题，仅生成整个文档块")
        return []
    
    # 分块处理
    chunks = []
    prev_end = 0
    for i, match in enumerate(title_matches):
        title_start = match.start()
        title_text = match.group().strip()
        clean_title = re.sub(r'^#?\s*', '', title_text)
        
        current_content_start = title_start
        current_content_end = title_matches[i+1].start() if (i+1 < len(title_matches)) else len(full_text)
        current_content = full_text[current_content_start:current_content_end].strip()
        
        # 构造分块内容
        chunk_content = f"{total_title}\n\n{current_content}"
        chunk_doc = Document(
            page_content=chunk_content,
            metadata={
                "placeholder_map": json.dumps(placeholder_map, ensure_ascii=False),
                "title": clean_title,
                "total_title": total_title,
                "chunk_type": "title_based"
            }
        )
        chunks.append(chunk_doc)
        prev_end = current_content_end
    
    logger.info(f"✅ 按一级标题分块完成：{len(chunks)}个分块")
    return chunks

# ======================== 生成整个文档块函数 ========================
def create_full_doc_chunk(full_text, placeholder_map):
    """生成整个文档的独立分块"""
    # 强制确保placeholder_map是字典
    if not isinstance(placeholder_map, dict):
        logger.warning(f"⚠️ 生成整文档块时占位符映射不是字典，重置为空字典")
        placeholder_map = {}
    
    lines = [line.strip() for line in full_text.split('\n') if line.strip()]
    total_title = lines[0] if lines else "参与纽胤文化宫业务操作流程"
    
    full_content = f"{total_title}\n\n{full_text}"
    full_doc_chunk = Document(
        page_content=full_content,
        metadata={
            "placeholder_map": json.dumps(placeholder_map, ensure_ascii=False),
            "title": "完整文档",
            "total_title": total_title,
            "chunk_type": "full_document"
        }
    )
    
    logger.info(f"✅ 生成整个文档块完成")
    return full_doc_chunk

# ======================== 向量库初始化函数 ========================
def init_chramo():
    """初始化Chroma向量库（BGE-M3模型）"""
    global vectorstore, retriever, rag_chain
    os.makedirs(chroma_persist_dir, exist_ok=True)
    try:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        embeddings = HuggingFaceEmbeddings(
            model_name=r"C:\Users\admin\Desktop\BAAI\bge-m3",  # 替换为你的BGE-M3模型路径
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}
        )
        vectorstore = Chroma(
            persist_directory=chroma_persist_dir,
            embedding_function=embeddings
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_N_CANDIDATES})
        logger.info("✅ 向量库初始化成功")
    except Exception as e:
        logger.error(f"❌ 向量库初始化失败：{e}")

# ======================== 核心：PDF精准解析（保留重复图片位置+复用文件） ========================
# ======================== 核心：PDF精准解析（最终版） ========================
def parse_pdf_with_fixed_image_position(pdf_path):
    """
    解析PDF，完美支持：
    1. 同一位置的重复识别图片 → 仅保留1个占位符（去重）
    2. 不同位置的相同内容图片 → 保留独立占位符，复用图片文件
    返回：(带占位符的Document列表, 图片信息列表)
    """
    doc = fitz.open(pdf_path)
    page_docs = []
    all_img_info = []
    img_hash_to_info = {}       # 哈希→图片信息映射（复用文件）
    POSITION_TOLERANCE = 2.0    # 位置容差（像素），判断是否为同一物理位置

    for page_num in range(len(doc)):
        page = doc[page_num]
        page_placeholder_map = {}  # 每页占位符映射
        text_blocks = page.get_text_blocks()
        text_blocks.sort(key=lambda block: (block[1], block[0]))  # 按页面布局排序

        # 步骤1：收集所有图片，记录位置+内容哈希
        page_img_records = []  # 格式：(y0, x0, width, height, img_bytes, img_type, img_data)
        processed_positions = []  # 记录已处理的位置（避免同一位置重复）

        # 1.1 处理原生图片
        page_images = page.get_images(full=True)
        for img in page_images:
            xref = img[0]
            try:
                base_image = doc.extract_image(xref)
                img_bytes = base_image["image"]
                img_ext = base_image["ext"]
                
                # 获取图片在页面的精确位置
                img_rects = page.get_image_rects(xref)
                if not img_rects:
                    continue
                rect = img_rects[0]
                x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
                width = x1 - x0
                height = y1 - y0

                # 判断是否为同一物理位置（容差内）
                is_duplicate_pos = False
                for (exist_y0, exist_x0, exist_w, exist_h) in processed_positions:
                    if (abs(y0 - exist_y0) < POSITION_TOLERANCE and 
                        abs(x0 - exist_x0) < POSITION_TOLERANCE and 
                        abs(width - exist_w) < POSITION_TOLERANCE and 
                        abs(height - exist_h) < POSITION_TOLERANCE):
                        is_duplicate_pos = True
                        break
                if is_duplicate_pos:
                    continue  # 同一位置，跳过
                
                processed_positions.append((y0, x0, width, height))
                page_img_records.append((y0, x0, width, height, img_bytes, img_ext, 'native', img))
            except Exception as e:
                logger.warning(f"⚠️ 处理原生图片失败（xref={xref}）：{e}")
                continue

        # 1.2 处理XObject图片
        xobjects = page.get_xobjects()
        if isinstance(xobjects, dict):
            for xobj_name, xobj in xobjects.items():
                if xobj.get('type') == 1 and 'image' in xobj:
                    try:
                        img_bytes = xobj['image']
                        img_ext = xobj.get('ext', 'png')
                        rect = xobj['rect']
                        x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
                        width = x1 - x0
                        height = y1 - y0

                        # 判断是否为同一物理位置
                        is_duplicate_pos = False
                        for (exist_y0, exist_x0, exist_w, exist_h) in processed_positions:
                            if (abs(y0 - exist_y0) < POSITION_TOLERANCE and 
                                abs(x0 - exist_x0) < POSITION_TOLERANCE and 
                                abs(width - exist_w) < POSITION_TOLERANCE and 
                                abs(height - exist_h) < POSITION_TOLERANCE):
                                is_duplicate_pos = True
                                break
                        if is_duplicate_pos:
                            continue
                        
                        processed_positions.append((y0, x0, width, height))
                        page_img_records.append((y0, x0, width, height, img_bytes, img_ext, 'xobject', (xobj_name, xobj)))
                    except Exception as e:
                        logger.warning(f"⚠️ 处理XObject图片失败（name={xobj_name}）：{e}")
                        continue
        elif isinstance(xobjects, list):
            for idx, xobj in enumerate(xobjects):
                if isinstance(xobj, dict) and xobj.get('type') == 1 and 'image' in xobj:
                    try:
                        img_bytes = xobj['image']
                        img_ext = xobj.get('ext', 'png')
                        rect = xobj['rect']
                        x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
                        width = x1 - x0
                        height = y1 - y0

                        is_duplicate_pos = False
                        for (exist_y0, exist_x0, exist_w, exist_h) in processed_positions:
                            if (abs(y0 - exist_y0) < POSITION_TOLERANCE and 
                                abs(x0 - exist_x0) < POSITION_TOLERANCE and 
                                abs(width - exist_w) < POSITION_TOLERANCE and 
                                abs(height - exist_h) < POSITION_TOLERANCE):
                                is_duplicate_pos = True
                                break
                        if is_duplicate_pos:
                            continue
                        
                        processed_positions.append((y0, x0, width, height))
                        xobj_name = f"xobj_{page_num}_{idx}"
                        page_img_records.append((y0, x0, width, height, img_bytes, img_ext, 'xobject', (xobj_name, xobj)))
                    except Exception as e:
                        logger.warning(f"⚠️ 处理XObject图片失败（idx={idx}）：{e}")
                        continue

        # 步骤2：按位置排序，插入独立占位符（不同位置同图片保留）
        # 按y0（垂直位置）排序，确保从上到下处理
        page_img_records.sort(key=lambda x: x[0])
        merged_content = []
        text_block_idx = 0
        text_block_count = len(text_blocks)

        for (y0, x0, width, height, img_bytes, img_ext, img_type, img_data) in page_img_records:
            # 图片有效性校验
            if not img_bytes or len(img_bytes) > MAX_IMG_SIZE or not is_valid_image(img_bytes):
                continue

            # 计算内容哈希（复用文件）
            img_md5 = hashlib.md5(img_bytes).hexdigest()
            # 生成独立占位符（每个位置唯一）
            placeholder = generate_placeholder()

            # 复用已有图片文件（避免重复存储）
            if img_md5 in img_hash_to_info:
                logger.info(f"⚠️ PDF第{page_num+1}页位置({x0:.1f},{y0:.1f})图片重复（MD5：{img_md5}），复用文件，保留独立占位符")
                existing_info = img_hash_to_info[img_md5]
                img_id = existing_info["img_id"]
                img_url = existing_info["img_url"]
            else:
                # 新图片：保存文件并记录映射
                img_id = f"{uuid.uuid4()}.{img_ext}"
                img_save_path = os.path.join(IMAGES_DIR, img_id)
                with open(img_save_path, "wb") as f:
                    f.write(img_bytes)
                img_url = f"{BACKEND_HOST}/api/knowledge/image/{img_id}"
                img_hash_to_info[img_md5] = {
                    "img_id": img_id,
                    "img_url": img_url,
                    "md5": img_md5
                }

            # 记录图片信息（每个位置独立）
            img_info = {
                "img_id": img_id,
                "img_url": img_url,
                "page_num": page_num + 1,
                "placeholder": placeholder,
                "source": f"PDF第{page_num+1}页位置({x0:.1f},{y0:.1f})",
                "position": (x0, y0, width, height),
                "is_inline": True,
                "md5": img_md5
            }
            all_img_info.append(img_info)
            page_placeholder_map[placeholder] = img_info

            # 插入占位符到文本流（精准匹配位置）
            while text_block_idx < text_block_count:
                tb = text_blocks[text_block_idx]
                tb_x0, tb_y0, tb_x1, tb_y1, tb_text = tb[0], tb[1], tb[2], tb[3], tb[4]
                if tb_y1 < y0:
                    # 文本块在图片上方：先加文本
                    if tb_text.strip():
                        merged_content.append(tb_text.strip())
                    text_block_idx += 1
                else:
                    # 图片位置：插入独立占位符
                    merged_content.append(placeholder)
                    if tb_text.strip():
                        merged_content.append(tb_text.strip())
                    text_block_idx += 1
                    break
            # 文本块处理完，直接加占位符
            if text_block_idx >= text_block_count:
                merged_content.append(placeholder)

        # 步骤3：添加剩余文本块
        while text_block_idx < text_block_count:
            tb_text = text_blocks[text_block_idx][4]
            if tb_text.strip():
                merged_content.append(tb_text.strip())
            text_block_idx += 1

        # 构造页面Document
        page_text = "\n\n".join(merged_content)
        page_doc = Document(
            page_content=page_text,
            metadata={
                "page_num": page_num + 1,
                "filename": os.path.basename(pdf_path),
                "placeholder_map": json.dumps(page_placeholder_map, ensure_ascii=False),
                "img_count": len(page_placeholder_map)
            }
        )
        page_docs.append(page_doc)

    doc.close()
    logger.info(f"✅ PDF解析完成：共{len(all_img_info)}个图片位置（实际存储{len(img_hash_to_info)}张图片）")
    return page_docs, all_img_info

# ======================== 重构版：DOCX图片解析（保留重复图片位置+复用文件） ========================
def parse_docx_with_images(docx_path):
    """解析DOCX，占位符严格插入原图片位置，保留重复图片位置（独立占位符），复用图片文件"""
    from io import BytesIO

    all_img_info = []
    # 强制初始化字典
    placeholder_map = {}
    processed_img_ids = set()  # 存储图片MD5/embed_id，用于去重
    
    # 读取DOCX到内存
    with open(docx_path, 'rb') as f:
        docx_bytes = f.read()
    docx_doc = DocxDocument(BytesIO(docx_bytes))
    logger.debug(f"📄 开始解析DOCX：{docx_path}，段落数：{len(docx_doc.paragraphs)}")

    # 处理单个Run中的图片
    def process_run_images(para, run, para_idx, run_idx, source="paragraph"):
        try:
            if not run.element.xml or 'blip' not in run.element.xml:
                return False
            
            root = parse_xml(f"<root {nsdecls('a', 'r', 'w')}>{run.element.xml}</root>")
            blip_elems = root.findall('.//a:blip', namespaces={'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'})
            if not blip_elems:
                return False

            for blip_elem in blip_elems:
                embed_id = blip_elem.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')
                if not embed_id:
                    continue

                if not run.part or not run.part.related_parts:
                    continue
                img_part = run.part.related_parts.get(embed_id)
                if not img_part:
                    continue

                if img_part.content_type not in VALID_IMAGE_TYPES:
                    logger.warning(f"⚠️ 跳过非图片资源")
                    continue
                img_bytes = img_part.blob
                if len(img_bytes) > MAX_IMG_SIZE or not is_valid_image(img_bytes):
                    logger.warning(f"⚠️ 图片无效或过大")
                    continue

                # 图片内容MD5去重（核心修改：保留位置，复用文件）
                img_md5 = hashlib.md5(img_bytes).hexdigest()
                # 生成新的独立占位符
                placeholder = generate_placeholder()

                if img_md5 in processed_img_ids:
                    # 复用已有图片文件，保留当前位置的占位符
                    logger.info(f"⚠️ DOCX图片内容重复（MD5：{img_md5}），复用图片文件，保留独立占位符")
                    # 查找已存在的图片信息
                    existing_info = None
                    for info in all_img_info:
                        if info.get("md5") == img_md5:
                            existing_info = info
                            break
                    if existing_info:
                        img_id = existing_info["img_id"]
                        img_url = existing_info["img_url"]
                    else:
                        # 兜底：重新保存
                        img_id = f"{uuid.uuid4()}.{img_ext}"
                        img_save_path = os.path.join(IMAGES_DIR, img_id)
                        with open(img_save_path, "wb") as f:
                            f.write(img_bytes)
                        img_url = f"{BACKEND_HOST}/api/knowledge/image/{img_id}"
                else:
                    # 新图片：保存+记录哈希
                    processed_img_ids.add(img_md5)
                    processed_img_ids.add(embed_id)
                    img_ext = img_part.content_type.split('/')[-1]
                    img_ext = 'jpg' if img_ext == 'jpeg' else img_ext
                    img_id = f"{uuid.uuid4()}.{img_ext}"
                    img_save_path = os.path.join(IMAGES_DIR, img_id)
                    with open(img_save_path, "wb") as f:
                        f.write(img_bytes)
                    img_url = f"{BACKEND_HOST}/api/knowledge/image/{img_id}"

                # 插入独立占位符到Run
                original_run_text = run.text or ""
                if not original_run_text.strip():
                    run.text = placeholder
                else:
                    run.text = f"{original_run_text[:len(original_run_text)//2]} {placeholder} {original_run_text[len(original_run_text)//2:]}"

                # 记录当前位置的图片信息
                img_info = {
                    "img_id": img_id,
                    "img_url": img_url,
                    "page_num": 1,
                    "placeholder": placeholder,
                    "para_idx": para_idx,
                    "run_idx": run_idx,
                    "source": source,
                    "is_inline": True,
                    "md5": img_md5
                }
                all_img_info.append(img_info)
                placeholder_map[placeholder] = img_info
            return True
        except Exception as e:
            logger.warning(f"⚠️ 处理图片失败：{e}", exc_info=True)
            return False

    # 处理普通段落图片
    for para_idx, para in enumerate(docx_doc.paragraphs):
        for run_idx, run in enumerate(para.runs):
            process_run_images(para, run, para_idx, run_idx, source="普通段落")

    # 处理表格图片
    for table_idx, table in enumerate(docx_doc.tables):
        for row_idx, row in enumerate(table.rows):
            for cell_idx, cell in enumerate(row.cells):
                for para_idx, para in enumerate(cell.paragraphs):
                    for run_idx, run in enumerate(para.runs):
                        process_run_images(
                            para, run,
                            para_idx=f"表格{table_idx}_行{row_idx}_单元格{cell_idx}_段落{para_idx}",
                            run_idx=run_idx,
                            source=f"表格{table_idx}"
                        )

    # 处理页眉页脚图片
    for section_idx, section in enumerate(docx_doc.sections):
        # 页眉
        for header_type, header in [("默认页眉", section.header), ("首页页眉", section.first_page_header), ("偶数页页眉", section.even_page_header)]:
            if not header:
                continue
            for para_idx, para in enumerate(header.paragraphs):
                for run_idx, run in enumerate(para.runs):
                    process_run_images(
                        para, run,
                        para_idx=f"节{section_idx}_{header_type}_段落{para_idx}",
                        run_idx=run_idx,
                        source=header_type
                    )
        # 页脚
        for footer_type, footer in [("默认页脚", section.footer), ("首页页脚", section.first_page_footer), ("偶数页页脚", section.even_page_footer)]:
            if not footer:
                continue
            for para_idx, para in enumerate(footer.paragraphs):
                for run_idx, run in enumerate(para.runs):
                    process_run_images(
                        para, run,
                        para_idx=f"节{section_idx}_{footer_type}_段落{para_idx}",
                        run_idx=run_idx,
                        source=footer_type
                    )

    # 处理浮动图片
    doc_xml = docx_doc.element.xml
    root = ET.fromstring(doc_xml)
    drawing_elems = root.findall('.//w:drawing', namespaces={'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'})
    for draw_idx, draw_elem in enumerate(drawing_elems):
        try:
            anchor_elem = draw_elem.find('.//wp:anchor', namespaces={'wp': 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'})
            if not anchor_elem:
                continue

            anchor_id = anchor_elem.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
            if not anchor_id:
                continue

            # 找到锚定段落
            anchor_para = None
            anchor_para_idx = -1
            for para_idx, para in enumerate(docx_doc.paragraphs):
                if anchor_id in para._p.xml:
                    anchor_para = para
                    anchor_para_idx = para_idx
                    break
            if not anchor_para:
                continue

            # 提取图片数据
            img_part = None
            for run in anchor_para.runs:
                if run.part and anchor_id in run.part.related_parts:
                    img_part = run.part.related_parts[anchor_id]
                    break
            if not img_part:
                continue

            img_bytes = img_part.blob
            if len(img_bytes) > MAX_IMG_SIZE or not is_valid_image(img_bytes):
                continue
                
            # 核心修改：保留浮动图片位置，复用文件
            img_md5 = hashlib.md5(img_bytes).hexdigest()
            # 生成新的独立占位符
            placeholder = generate_placeholder()

            if img_md5 in processed_img_ids:
                logger.info(f"⚠️ DOCX浮动图片内容重复（MD5：{img_md5}），复用图片文件，保留独立占位符")
                # 复用已有图片信息
                existing_info = None
                for info in all_img_info:
                    if info.get("md5") == img_md5:
                        existing_info = info
                        break
                if existing_info:
                    img_id = existing_info["img_id"]
                    img_url = existing_info["img_url"]
                else:
                    img_ext = img_part.content_type.split('/')[-1]
                    img_ext = 'jpg' if img_ext == 'jpeg' else img_ext
                    img_id = f"{uuid.uuid4()}.{img_ext}"
                    img_save_path = os.path.join(IMAGES_DIR, img_id)
                    with open(img_save_path, "wb") as f:
                        f.write(img_bytes)
                    img_url = f"{BACKEND_HOST}/api/knowledge/image/{img_id}"
            else:
                processed_img_ids.add(img_md5)
                img_ext = img_part.content_type.split('/')[-1]
                img_ext = 'jpg' if img_ext == 'jpeg' else img_ext
                img_id = f"{uuid.uuid4()}.{img_ext}"
                img_save_path = os.path.join(IMAGES_DIR, img_id)
                with open(img_save_path, "wb") as f:
                    f.write(img_bytes)
                img_url = f"{BACKEND_HOST}/api/knowledge/image/{img_id}"

            # 插入独立占位符到锚定段落
            para_text = anchor_para.text.strip()
            if not para_text:
                anchor_para.text = placeholder
            else:
                anchor_para.text = f"{placeholder} {para_text}"

            # 记录当前位置的图片信息
            img_info = {
                "img_id": img_id,
                "img_url": img_url,
                "page_num": 1,
                "placeholder": placeholder,
                "para_idx": anchor_para_idx,
                "run_idx": -1,
                "is_inline": False,
                "source": f"浮动图片_{draw_idx}",
                "position": "anchored",
                "md5": img_md5
            }
            all_img_info.append(img_info)
            placeholder_map[placeholder] = img_info

        except Exception as e:
            logger.warning(f"⚠️ 浮动图片处理失败：{e}", exc_info=True)
            continue

    # 合并文档内容（核心修改：移除自定义标签）
    final_text_parts = []
    # 页眉：仅保留文本，去掉【默认页眉】等标签
    for section_idx, section in enumerate(docx_doc.sections):
        for header_type, header in [("默认页眉", section.header), ("首页页眉", section.first_page_header), ("偶数页页眉", section.even_page_header)]:
            if not header:
                continue
            header_text = "\n".join([p.text.strip() for p in header.paragraphs if p.text.strip()])
            if header_text:
                final_text_parts.append(header_text)  # 去掉【{header_type}】标签
    # 正文+表格：移除表格的自定义标注
    for elem in docx_doc.element.body:
        if elem.tag.endswith('p'):
            para_idx = [i for i, p in enumerate(docx_doc.paragraphs) if p._p == elem][0]
            para_text = docx_doc.paragraphs[para_idx].text.strip()
            if para_text:
                final_text_parts.append(para_text)
        elif elem.tag.endswith('tbl'):
            table_idx = [i for i, t in enumerate(docx_doc.tables) if t._tbl == elem][0]
            table = docx_doc.tables[table_idx]
            table_text = []
            for row_idx, row in enumerate(table.rows):
                row_text = []
                for cell_idx, cell in enumerate(row.cells):
                    cell_text = "\n".join([p.text.strip() for p in cell.paragraphs if p.text.strip()])
                    if cell_text:
                        row_text.append(cell_text)  # 去掉「单元格X：」标签
                if row_text:
                    table_text.append(" | ".join(row_text))  # 去掉「第X行：」标签
            if table_text:
                final_text_parts.append("\n".join(table_text))  # 去掉「【表格X】」标签
    # 页脚：仅保留文本，去掉【默认页脚】等标签
    for section_idx, section in enumerate(docx_doc.sections):
        for footer_type, footer in [("默认页脚", section.footer), ("首页页脚", section.first_page_footer), ("偶数页页脚", section.even_page_footer)]:
            if not footer:
                continue
            footer_text = "\n".join([p.text.strip() for p in footer.paragraphs if p.text.strip()])
            if footer_text:
                final_text_parts.append(footer_text)  # 去掉【{footer_type}】标签

    final_text = "\n\n".join(final_text_parts)
    logger.info(f"✅ DOCX解析完成：提取图片位置数：{len(all_img_info)}（去重后实际文件数{len([x for x in processed_img_ids if len(x) == 32])}个）")
    return [Document(
        page_content=final_text,
        metadata={
            "page_num": 1,
            "filename": os.path.basename(docx_path),
            "placeholder_map": json.dumps(placeholder_map if isinstance(placeholder_map, dict) else {}, ensure_ascii=False),
            "img_count": len(all_img_info)
        }
    )], all_img_info

# ======================== 工具函数：文档格式化 ========================
def format_docs(docs):
    """格式化文档列表为字符串"""
    return "\n\n".join(doc.page_content for doc in docs)

# ======================== 工具函数：图片占位符替换（强类型版） ========================
def replace_img_placeholders(text, placeholder_map):
    """替换图片占位符为链接（强类型校验）"""
    # 强制类型检查：如果不是字典，直接重置为空字典
    if not isinstance(placeholder_map, dict):
        logger.error(f"⚠️ 占位符映射类型错误：期望dict，实际是{type(placeholder_map)}，已重置为空字典")
        placeholder_map = {}
    
    if not placeholder_map:
        logger.debug("📌 占位符映射为空，无需替换图片")
        return text
    
    replaced_count = 0
    # 确保是字典后遍历items()
    for placeholder, img_info in placeholder_map.items():
        if placeholder in text:
            img_markdown = f"![文档图片（来源：{img_info.get('source', '未知')}）]({img_info['img_url']})"
            text = text.replace(placeholder, img_markdown)
            replaced_count += 1
            logger.debug(f"🔄 替换占位符 {placeholder} → 图片链接")
    
    logger.info(f"✅ 完成图片占位符替换，共替换 {replaced_count} 个")
    return text

# ======================== 工具函数：媒体占位符替换 ========================
def replace_media_placeholders(text, placeholder_map):
    """替换图片+视频占位符"""
    logger.debug(f"📥 待替换文本长度：{len(text)}")
    
    # 替换图片（强类型）
    text = replace_img_placeholders(text, placeholder_map)
    
    # 替换视频
    words = text.split()
    replaced_words = []
    video_replaced_count = 0
    for word in words:
        file_name, file_ext = os.path.splitext(word)
        if file_ext.lower() in SUPPORTED_VIDEO_EXTENSIONS:
            safe_video_name = safe_filename(word)
            video_url = f"{BACKEND_HOST}/api/knowledge/video/{safe_video_name}"
            replaced_words.append(video_url)
            video_replaced_count += 1
        else:
            replaced_words.append(word)
    
    text = ' '.join(replaced_words)
    logger.info(f"✅ 媒体替换完成：图片{len(placeholder_map)}个，视频{video_replaced_count}个")
    return text

# ======================== 文件上传接口 ========================
@app.route('/api/knowledge/upload/file', methods=['POST'])
def upload_file():
    """文件上传接口（PDF/TEXT/DOCX）"""
    try:
        # 获取参数
        file = request.files.get('file')
        SM = request.form.get('name')
        file_type = request.form.get('type')

        # 参数校验
        if not file or not SM or not file_type:
            logger.error("❌ 上传参数不完整")
            return jsonify({
                'success': False,
                'message': '参数不完整（文件/名称/类型不能为空）'
            }), 400

        # 路径处理
        entry = file.filename
        safe_entry = safe_filename(entry)
        file_path = os.path.join(DOCUMENTS_DIR, safe_entry)

        # 重名检测
        if os.path.exists(file_path):
            logger.error(f"❌ 文件已存在：{file_path}")
            return jsonify({
                'success': False,
                'message': f'文件 "{entry}" 已存在，无法重复上传。'
            }), 409

        # 保存文件
        file.save(file_path)
        file_ext = os.path.splitext(safe_entry)[1].lower()
        logger.info(f"📤 保存文件：{file_path}")

        # 类型校验
        supported_types = {
            'text': ['.txt'],
            'pdf': ['.pdf'],
            'docx': ['.docx']
        }
        if file_type not in supported_types or file_ext not in supported_types[file_type]:
            os.remove(file_path)
            logger.error(f"❌ 文件类型不匹配")
            return jsonify({
                'success': False,
                'message': f'文件类型不匹配或不支持。'
            }), 415

        # 加载文档+提取图片
        docs = []
        img_info_list = []
        # 强制初始化字典
        placeholder_map = {}
        if file_type == 'text':
            encodings = ['utf-8', 'gbk', 'gb2312', 'big5', 'ANSI']
            for encoding in encodings:
                try:
                    loader = TextLoader(file_path, encoding=encoding)
                    docs = loader.load()
                    logger.info(f"✅ 文本文件加载成功")
                    break
                except Exception as e:
                    if encoding == encodings[-1]:
                        os.remove(file_path)
                        logger.error(f"❌ 文本文件加载失败：{e}")
                        return jsonify({
                            'success': False,
                            'message': f'编码错误: {str(e)}'
                        }), 500
            placeholder_map = {}
        elif file_type == 'pdf':
            docs, img_info_list = parse_pdf_with_fixed_image_position(file_path)
            # 合并占位符映射（增加类型检查）
            for doc in docs:
                page_ph_str = doc.metadata.get('placeholder_map', '{}')
                try:
                    page_ph_map = json.loads(page_ph_str)
                    if isinstance(page_ph_map, dict):
                        placeholder_map.update(page_ph_map)
                    else:
                        logger.warning(f"⚠️ PDF占位符映射非字典，类型为{type(page_ph_map)}，跳过")
                except json.JSONDecodeError:
                    logger.error(f"⚠️ 解析PDF占位符映射失败，字符串：{page_ph_str}")
        elif file_type == 'docx':
            try:
                docs, img_info_list = parse_docx_with_images(file_path)
                if docs:
                    doc_ph_str = docs[0].metadata.get('placeholder_map', '{}')
                    doc_ph_map = json.loads(doc_ph_str)
                    if isinstance(doc_ph_map, dict):
                        placeholder_map = doc_ph_map
                    else:
                        logger.warning(f"⚠️ DOCX占位符映射非字典，重置为空字典")
                        placeholder_map = {}
            except Exception as e:
                os.remove(file_path)
                logger.error(f"❌ 解析DOCX失败: {e}")
                return jsonify({
                    'success': False,
                    'message': f'解析DOCX图片失败: {str(e)}'
                }), 500

        # 空文档校验
        if not docs or all(not doc.page_content.strip() for doc in docs):
            os.remove(file_path)
            for img_info in img_info_list:
                img_path = os.path.join(IMAGES_DIR, img_info["img_id"])
                if os.path.exists(img_path):
                    os.remove(img_path)
            logger.error(f"❌ 文件内容为空")
            return jsonify({
                'success': False,
                'message': f'文件 "{entry}" 内容为空。'
            }), 400

        # 生成双重分块
        full_text = "\n\n".join([doc.page_content for doc in docs])
        title_based_chunks = split_by_level1_title(full_text, placeholder_map)
        full_doc_chunk = create_full_doc_chunk(full_text, placeholder_map)
        all_chunks = title_based_chunks + [full_doc_chunk]

        # 补充metadata
        for idx, chunk in enumerate(all_chunks):
            chunk.metadata.update({
                "filename": safe_entry,
                "file_type": file_type,
                "chunk_idx": idx,
                "total_title": chunk.metadata.get('total_title', '参与纽胤文化宫业务操作流程'),
                "img_count": len(img_info_list)
            })

        # 向量入库
        vectorstore.add_documents(all_chunks)
        logger.info(f"✅ 向量入库完成：总块数={len(all_chunks)}")

        # 记录元信息
        file_info = {
            'original_filename': safe_entry,
            'type': file_type,
            'SM': SM,
            'path': file_path,
            'images': img_info_list,
            'img_count': len(img_info_list),
            'title_chunk_count': len(title_based_chunks),
            'full_doc_chunk_count': 1,
            'total_chunk_count': len(all_chunks)
        }

        # 更新元信息文件
        existing = json.load(open(LINKS_FILE, 'r', encoding='utf-8')) if os.path.exists(LINKS_FILE) else []
        existing.append(file_info)
        with open(LINKS_FILE, 'w', encoding='utf-8') as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)

        logger.info(f"✅ 文件 [{safe_entry}] 处理完成")
        return jsonify({
            'success': True,
            'message': f'文件 "{entry}" 上传成功，提取到 {len(img_info_list)} 个图片位置（实际存储 {len(set([x["img_id"] for x in img_info_list]))} 张图片），总块数 {len(all_chunks)}。',
            'img_count': len(img_info_list),
            'title_chunk_count': len(title_based_chunks),
            'full_doc_chunk_count': 1,
            'total_chunk_count': len(all_chunks)
        }), 200

    except Exception as e:
        logger.error(f"❌ 文件上传出错：{e}", exc_info=True)
        return jsonify({
            'success': False,
            'message': f'服务器内部错误：{str(e)}'
        }), 500

# ======================== SocketIO实时通信 ========================
@socketio.on('connect')
def handle_connect():
    logger.info('✅ 客户端已连接')

@socketio.on('message')
def handle_message(data):
    """处理客户端消息，返回RAG结果"""
    message = data.get('message', '')
    userId2 = data.get('userId', '')
    logger.info(f'📩 接收到用户 [{userId2}] 的消息: {message}')
    
    processed_message = query_rag(message)
    
    socketio.emit('response', {
        'message': processed_message,
        'userId': userId2
    })

@socketio.on('disconnect')
def handle_disconnect():
    logger.info('❌ 客户端已断开连接')

# ======================== 图片访问接口 ========================
@app.route('/api/knowledge/image/<path:img_id>', methods=['GET'])
def get_knowledge_image(img_id):
    """返回提取的图片文件"""
    try:
        logger.debug(f"🔍 访问图片：{img_id}")
        return send_from_directory(IMAGES_DIR, img_id)
    except FileNotFoundError:
        logger.error(f"❌ 图片不存在：{img_id}")
        return jsonify({
            'success': False,
            'message': f'图片 "{img_id}" 不存在'
        }), 404
    except Exception as e:
        logger.error(f"❌ 图片加载失败: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'message': f'图片加载失败: {str(e)}'
        }), 500

# ======================== 视频相关接口 ========================
@app.route('/api/knowledge/video/<path:video_name>', methods=['GET'])
def get_knowledge_video(video_name):
    """返回视频文件"""
    try:
        safe_video_name = safe_filename(video_name)
        return send_from_directory(VIDEO_DIR, safe_video_name)
    except FileNotFoundError:
        logger.error(f"❌ 视频不存在：{video_name}")
        return jsonify({
            'success': False,
            'message': f'视频 "{video_name}" 不存在'
        }), 404
    except Exception as e:
        logger.error(f"❌ 视频加载失败: {e}")
        return jsonify({
            'success': False,
            'message': f'视频加载失败: {str(e)}'
        }), 500

@app.route('/api/knowledge/upload/video', methods=['POST'])
def upload_video():
    """视频上传接口"""
    try:
        file = request.files.get('video')
        if not file:
            return jsonify({
                'success': False,
                'message': '请选择要上传的视频文件'
            }), 400
        
        original_filename = file.filename
        filename = safe_filename(original_filename)
        file_ext = os.path.splitext(filename)[1].lower()
        
        if file_ext not in SUPPORTED_VIDEO_EXTENSIONS:
            return jsonify({
                'success': False,
                'message': f'不支持的视频格式（{file_ext}）'
            }), 415
        
        video_save_path = os.path.join(VIDEO_DIR, filename)
        if os.path.exists(video_save_path):
            name, ext = os.path.splitext(filename)
            count = 1
            while os.path.exists(os.path.join(VIDEO_DIR, f"{name}_{count}{ext}")):
                count += 1
            filename = f"{name}_{count}{ext}"
            video_save_path = os.path.join(VIDEO_DIR, filename)
        
        file.save(video_save_path)
        video_url = f"{BACKEND_HOST}/api/knowledge/video/{filename}"
        return jsonify({
            'success': True,
            'message': f'视频 "{filename}" 上传成功',
            'video_name': filename,
            'video_url': video_url
        }), 200
    
    except Exception as e:
        logger.error(f"❌ 视频上传失败：{e}", exc_info=True)
        return jsonify({
            'success': False,
            'message': f'服务器错误：{str(e)}'
        }), 500

@app.route('/api/knowledge/video/list', methods=['GET'])
def get_video_list():
    """获取视频列表"""
    try:
        video_files = []
        for filename in os.listdir(VIDEO_DIR):
            file_ext = os.path.splitext(filename)[1].lower()
            if file_ext in SUPPORTED_VIDEO_EXTENSIONS:
                video_url = f"{BACKEND_HOST}/api/knowledge/video/{filename}"
                file_size = os.path.getsize(os.path.join(VIDEO_DIR, filename))
                file_size_mb = round(file_size / 1024 / 1024, 2)
                
                video_files.append({
                    'name': filename,
                    'url': video_url,
                    'size_mb': file_size_mb,
                    'ext': file_ext,
                    'operations': ['play', 'delete']
                })
        
        return jsonify({
            'success': True,
            'data': video_files
        }), 200
    except Exception as e:
        logger.error(f"❌ 获取视频列表失败: {e}")
        return jsonify({
            'success': False,
            'message': f'获取视频列表失败: {str(e)}'
        }), 500

@app.route('/api/knowledge/video/delete/<path:video_name>', methods=['DELETE'])
def delete_video(video_name):
    """删除视频"""
    try:
        safe_video_name = safe_filename(video_name)
        video_path = os.path.join(VIDEO_DIR, safe_video_name)
        
        if not os.path.exists(video_path):
            return jsonify({
                'success': False,
                'message': f'视频 "{video_name}" 不存在'
            }), 404
        
        os.remove(video_path)
        return jsonify({
            'success': True,
            'message': f'视频 "{video_name}" 删除成功'
        }), 200
    except Exception as e:
        logger.error(f"❌ 删除视频失败: {e}")
        return jsonify({
            'success': False,
            'message': f'删除视频失败: {str(e)}'
        }), 500

# ======================== 文件删除接口 ========================
@app.route('/api/knowledge/delete/<path:filename>', methods=['DELETE'])
def delete_resource(filename):
    """删除文件接口"""
    try:
        success = delete_resource_by_name(filename)
        if success:
            return jsonify({"success": True, "message": "删除成功"})
        else:
            return jsonify({"success": False, "message": "删除失败"}), 404
    except Exception as e:
        logger.error(f"❌ 删除出错: {e}", exc_info=True)
        return jsonify({"success": False, "message": f"删除出错: {str(e)}"}), 500

def delete_resource_by_name(target_name):
    """联动删除：文件+元信息+向量数据+图片"""
    links_file = "./knowledge_base/links.json"
    documents_dir = "./knowledge_base/documents"
    images_dir = "./knowledge_base/images"

    if not os.path.exists(links_file):
        logger.error(f"❌ 元信息文件不存在")
        return False

    with open(links_file, "r", encoding="utf-8") as f:
        links = json.load(f)

    target_entry = None
    target_idx = -1
    for idx, link in enumerate(links):
        if link.get("original_filename") == target_name:
            target_entry = link
            target_idx = idx
            break

    if target_entry is None:
        logger.error(f"❌ 未找到文件 [{target_name}]")
        return False

    # 删除关联图片
    img_info_list = target_entry.get("images", [])
    # 去重图片ID，避免重复删除
    unique_img_ids = set([img_info["img_id"] for img_info in img_info_list])
    for img_id in unique_img_ids:
        img_path = os.path.join(images_dir, img_id)
        if os.path.exists(img_path):
            try:
                os.remove(img_path)
                logger.info(f"✅ 已删除图片 [{img_id}]")
            except Exception as e:
                logger.warning(f"⚠️ 图片删除失败 {img_path}：{e}")

    # 删除文档文件
    file_path = os.path.join(documents_dir, target_name)
    if os.path.exists(file_path):
        os.remove(file_path)
        logger.info(f"✅ 已删除文档 [{target_name}]")

    # 删除元信息
    links.pop(target_idx)
    with open(links_file, "w", encoding="utf-8") as f:
        json.dump(links, f, ensure_ascii=False, indent=2)

    # 删除向量数据
    try:
        matching_result = vectorstore._collection.get(where={"filename": target_name})
        ids_to_delete = matching_result["ids"]
        if ids_to_delete:
            vectorstore.delete(ids=ids_to_delete)
            logger.info(f"✅ 已删除 {len(ids_to_delete)} 条向量数据")
    except Exception as e:
        logger.error(f"❌ 删除向量数据失败：{e}", exc_info=True)
        return False

    return True

# ======================== RAG查询核心函数 ========================
def query_rag(message):
    """双维度检索：向量+关键词"""
    try:
        logger.info(f"\n===== RAG双维度检索开始 =====")
        logger.info(f"📩 查询内容：{message}")
        
        # 向量检索Top-N
        docs_with_vector_score = vectorstore.similarity_search_with_score(message, k=TOP_N_CANDIDATES)
        if not docs_with_vector_score:
            logger.warning("❌ 未检索到相似文档")
            return f"未找到与「{message}」相关的知识，建议检查查询关键词。"
        
        # 计算融合相似度
        fusion_results = []
        for doc, vector_distance in docs_with_vector_score:
            vector_sim = 1 - min(vector_distance, 1.0)
            keyword_sim = calculate_keyword_similarity(message, doc.page_content)
            fusion_sim = (vector_sim * VECTOR_WEIGHT) + (keyword_sim * KEYWORD_WEIGHT)
            
            fusion_results.append({
                "doc": doc,
                "vector_sim": round(vector_sim, 4),
                "keyword_sim": round(keyword_sim, 4),
                "fusion_sim": round(fusion_sim, 4),
                "chunk_type": doc.metadata.get('chunk_type'),
                "title": doc.metadata.get('title')
            })
        
        # 排序取最优
        fusion_results.sort(key=lambda x: x["fusion_sim"], reverse=True)
        top_result = fusion_results[0]
        top_doc = top_result["doc"]
        fusion_sim = top_result["fusion_sim"]
        
        logger.info(f"📊 最优匹配：融合相似度={fusion_sim:.4f}，块类型={top_result['chunk_type']}")
        
        # 阈值过滤
        if fusion_sim < 0.05:
            logger.warning(f"❌ 相似度过低（{fusion_sim:.4f}）")
            return f"未找到与「{message}」高度相关的知识。"
        
        # 替换占位符
        placeholder_str = top_doc.metadata.get("placeholder_map", "{}")
        placeholder_map = {}
        try:
            placeholder_map = json.loads(placeholder_str)
            # 强制类型检查
            if not isinstance(placeholder_map, dict):
                logger.warning(f"⚠️ 查询时占位符映射非字典，重置为空字典")
                placeholder_map = {}
        except:
            logger.error(f"⚠️ 解析占位符映射失败")
            placeholder_map = {}
        
        result = replace_media_placeholders(top_doc.page_content, placeholder_map)
        
        logger.info(f"✅ RAG检索完成")
        return result
    
    except Exception as e:
        logger.error(f"❌ RAG检索失败：{e}", exc_info=True)
        return f"查询处理失败：{str(e)}"

# ======================== 知识库列表接口 ========================
@app.route('/api/knowledge/list', methods=['GET'])
def get_knowledge_list():
    """返回已上传文件列表"""
    try:
        links_file = "./knowledge_base/links.json"
        if not os.path.exists(links_file):
            return jsonify({'success': True, 'data': []})

        with open(links_file, "r", encoding="utf-8") as f:
            links = json.load(f)

        files = []
        for idx, link in enumerate(links, start=1):
            # 计算实际存储的图片数（去重）
            unique_img_count = len(set([x["img_id"] for x in link.get('images', [])]))
            files.append({
                'id': idx,
                'name': link.get('original_filename', ''),
                'type': link.get('type', ''),
                'SM': link.get('SM', ''),
                'image_count': len(link.get('images', [])),  # 图片位置数
                'unique_image_count': unique_img_count,       # 实际存储图片数
                'title_chunk_count': link.get('title_chunk_count', 0),
                'full_doc_chunk_count': link.get('full_doc_chunk_count', 0),
                'total_chunk_count': link.get('total_chunk_count', 0),
                'operations': ['download', 'delete']
            })

        return jsonify({'success': True, 'data': files})
    except Exception as e:
        logger.error(f"❌ 获取知识库列表失败: {e}")
        return jsonify({'success': False, 'message': str(e)}), 500

# ======================== 文件下载接口 ========================
@app.route('/api/knowledge/download/<path:filename>', methods=['GET'])
def downloadResource(filename):
    """文件下载接口"""
    try:
        safe_filename_ = safe_filename(filename)
        logger.info(f"📥 下载文件：{safe_filename_}")
        return send_from_directory(DOCUMENTS_DIR, safe_filename_, as_attachment=True)
    except Exception as e:
        logger.error(f"❌ 下载失败: {e}")
        return jsonify({
            'success': False,
            'message': f'下载失败: {str(e)}'
        }), 500

# ======================== HTTP RAG查询接口 ========================
@app.route('/api/rag/query', methods=['POST'])
def rag_http_query():
    """HTTP调用RAG查询"""
    try:
        req_data = request.get_json()
        user_message = req_data.get("message", "").strip()
        
        if not user_message:
            return jsonify({
                "success": False,
                "message": "请输入有效的查询内容"
            })
        
        rag_result = query_rag(user_message)
        
        return jsonify({
            "success": True,
            "data": {"answer": rag_result},
            "message": "查询成功"
        })
    except Exception as e:
        logger.error(f"HTTP调用RAG异常: {str(e)}")
        return jsonify({
            "success": False,
            "message": f"服务器错误: {str(e)}"
        })

# ======================== 页面路由 ========================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/knowledge.html')
def knowledge_page():
    return render_template('knowledge.html')

# ======================== 主函数 ========================
if __name__ == '__main__':
    """启动服务"""
    init_chramo()
    socketio.run(app, host='0.0.0.0', port=5174, debug=True)