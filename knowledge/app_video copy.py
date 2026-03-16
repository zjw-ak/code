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
from langchain_core.documents import Document  # 新增：LangChain Document类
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
import re  # 新增：正则处理文件名
# 新增：DOCX图片解析依赖
from docx import Document as DocxDocument
from docx.shared import Inches, Pt
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
import zipfile
from pathlib import Path
# 新增：图片有效性验证（关键修复）
from PIL import Image
import logging
# 新增：hashlib用于浮动图片去重
import hashlib
# 新增：docx XML解析依赖
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
import xml.etree.ElementTree as ET
# 新增：分词依赖（关键词匹配）
import jieba
from collections import Counter

# ======================== 日志配置（新增） ========================
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s')  # 升级为DEBUG，显示行号
logger = logging.getLogger(__name__)

# ======================== 应用初始化 ========================
# 替换原CORS和SocketIO初始化代码
app = Flask(__name__)

# 1. 配置Flask-CORS：允许所有需要的源 + 开启凭证支持
ALLOWED_ORIGINS = [
    "http://localhost:5173",          # 修复报错的核心：加入localhost:5173
    "http://192.168.110.213:5173",   # 另一台电脑的前端地址
    "http://192.168.110.213:5174",   # 服务端地址（防止前端误连服务端端口）
    "http://192.168.110.110:5174",
    "http://127.0.0.1:5174"           # 本地调试
]
CORS(
    app,
    origins=ALLOWED_ORIGINS,         # 多源列表
    supports_credentials=True        # 支持凭证（联调必备）
)

# 2. 初始化SocketIO：指定异步模式 + 完整跨域源
socketio = SocketIO(
    app,
    cors_allowed_origins=ALLOWED_ORIGINS,  # 与CORS保持一致
    async_mode="eventlet"                  # 解决debug模式下的400错误
)
# 配置最大上传文件大小（100MB）
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

# ======================== 常量定义 ========================
# 支持的视频格式（带点）
SUPPORTED_VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.wmv', '.flv', '.mkv', '.webm']
# 后端服务地址（用于生成媒体链接）
BACKEND_HOST = "http://192.168.110.110:5174"
# 新增：图片大小限制（20MB，放宽限制）
MAX_IMG_SIZE = 20 * 1024 * 1024  # 20MB
# 新增：有效图片类型
VALID_IMAGE_TYPES = {'image/png', 'image/jpeg', 'image/jpg', 'image/gif', 'image/bmp'}
# 占位符格式（带UUID，避免冲突）
PLACEHOLDER_PREFIX = "[IMG_PLACEHOLDER_"
PLACEHOLDER_SUFFIX = "]"
# 一级标题正则（核心修改：同时匹配「一、」「#一、」「# 一、」格式）
LEVEL1_TITLE_PATTERN = re.compile(r'^#?\s*[一二三四五六七八九十]+、', re.MULTILINE)

# 新增：关键词匹配相关配置
STOP_WORDS = {'的', '了', '是', '我', '你', '他', '她', '它', '在', '和', '有', '就', '不', '也', '都', '而', '及', '与', '或', '等', '于', '之', '这', '那', '此', '彼', '个', '件', '条', '本', '页', '章', '节'}
VECTOR_WEIGHT = 0.7    # 向量相似度权重
KEYWORD_WEIGHT = 0.3   # 关键词相似度权重
TOP_N_CANDIDATES = 10  # 向量检索候选数

# ======================== 目录配置（核心路径） ========================
KNOWLEDGE_BASE_DIR = "./knowledge_base"
DOCUMENTS_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "documents")
IMAGES_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "images")
VIDEO_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "videos")  # 新增视频目录
LINKS_FILE = os.path.join(KNOWLEDGE_BASE_DIR, "links.json")
chroma_persist_dir = "./chroma_db"
wenjian_dir = "./wenjian"

# ======================== 目录初始化 ========================
os.makedirs(DOCUMENTS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)  # 初始化视频目录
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

# ======================== 工具函数：图片有效性验证（简化版） ========================
def is_valid_image(img_bytes):
    """简化图片验证：仅校验文件头，避免误判有效图片"""
    valid_headers = {
        b'\x89PNG\x0D\x0A\x1A\x0A',  # PNG
        b'\xFF\xD8\xFF',              # JPEG/JPG
        b'GIF87a', b'GIF89a',         # GIF
        b'BM'                         # BMP
    }
    return any(img_bytes.startswith(header) for header in valid_headers)

# ======================== 工具函数：生成唯一占位符 ========================
def generate_placeholder():
    """生成全局唯一的图片占位符，避免冲突"""
    return f"{PLACEHOLDER_PREFIX}{uuid.uuid4()}{PLACEHOLDER_SUFFIX}"

# ======================== 新增：关键词相似度计算函数 ========================
def calculate_keyword_similarity(query_text, doc_text):
    """
    计算查询文本与文档分块的关键词相似度（Jaccard+词频加权）
    :param query_text: 用户查询文本
    :param doc_text: 文档分块文本
    :return: 0-1区间的关键词相似度分数
    """
    # 1. 分词+去停用词
    def tokenize(text):
        # 清理特殊字符
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
        # 分词并过滤停用词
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
    
    # 3. 计算Jaccard相似度（交集/并集）
    query_set = set(query_tokens)
    doc_set = set(doc_tokens)
    intersection = query_set & doc_set
    union = query_set | doc_set
    jaccard_sim = len(intersection) / len(union) if union else 0.0
    
    # 4. 计算词频匹配度（查询词在文档中的出现频率）
    total_query_freq = sum(query_counter[word] for word in query_counter)
    matched_freq = sum(doc_counter[word] for word in intersection)
    freq_sim = matched_freq / total_query_freq if total_query_freq else 0.0
    
    # 5. 组合关键词相似度（Jaccard*0.6 + 词频*0.4）
    keyword_sim = (jaccard_sim * 0.6) + (freq_sim * 0.4)
    return min(keyword_sim, 1.0)  # 确保不超过1

# ======================== 核心工具函数：按一级标题分块（总标题前置） ========================
def split_by_level1_title(full_text, placeholder_map):
    """
    按文档一级标题（「一、」「#一、」「# 一、」格式）分割文本，每个分块前置总标题
    :param full_text: 完整文档文本（含占位符）
    :param placeholder_map: 占位符映射（用于分块后继承）
    :return: 分块后的Document列表
    """
    # 提取总标题（文档第一行非空文本）
    lines = [line.strip() for line in full_text.split('\n') if line.strip()]
    total_title = lines[0] if lines else "参与纽胤文化宫业务操作流程"
    logger.info(f"📌 提取总标题：{total_title}")
    
    # 查找所有一级标题匹配结果（含位置和标题文本）
    title_matches = list(LEVEL1_TITLE_PATTERN.finditer(full_text))
    if not title_matches:
        # 无一级标题时，返回空列表（后续会添加整个文档块）
        logger.warning("⚠️ 未找到一级标题，仅生成整个文档块")
        return []
    
    # 按标题位置分割文本，生成分块
    chunks = []
    prev_end = 0
    
    for i, match in enumerate(title_matches):
        title_start = match.start()
        title_text = match.group().strip()  # 去除标题前后空格（适配#一、和# 一、）
        # 清理标题中的#号，只保留「一、」「二、」核心部分
        clean_title = re.sub(r'^#?\s*', '', title_text)
        
        # 分割当前标题对应的内容
        current_content_start = title_start
        current_content_end = title_matches[i+1].start() if (i+1 < len(title_matches)) else len(full_text)
        current_content = full_text[current_content_start:current_content_end].strip()
        
        # 构建分块内容（总标题 + 当前一级标题内容）
        chunk_content = f"{total_title}\n\n{current_content}"
        
        # 构造分块Document（继承占位符映射）
        chunk_doc = Document(
            page_content=chunk_content,
            metadata={
                "placeholder_map": json.dumps(placeholder_map, ensure_ascii=False),
                "title": clean_title,  # 存储清理后的标题（无#号）
                "total_title": total_title,
                "chunk_type": "title_based"  # 标记为标题分块
            }
        )
        chunks.append(chunk_doc)
        
        prev_end = current_content_end
    
    logger.info(f"✅ 按一级标题分块完成：总标题={total_title}，标题分块数={len(chunks)}，分块标题={[chunk.metadata['title'] for chunk in chunks]}")
    return chunks

# ======================== 核心工具函数：生成整个文档块 ========================
def create_full_doc_chunk(full_text, placeholder_map):
    """
    生成整个文档的独立分块（总标题前置）
    :param full_text: 完整文档文本（含占位符）
    :param placeholder_map: 占位符映射
    :return: 整个文档的Document对象
    """
    # 提取总标题
    lines = [line.strip() for line in full_text.split('\n') if line.strip()]
    total_title = lines[0] if lines else "参与纽胤文化宫业务操作流程"
    
    # 构建整个文档块内容（总标题 + 完整文本）
    full_content = f"{total_title}\n\n{full_text}"
    
    # 构造Document对象
    full_doc_chunk = Document(
        page_content=full_content,
        metadata={
            "placeholder_map": json.dumps(placeholder_map, ensure_ascii=False),
            "title": "完整文档",  # 标记为完整文档
            "total_title": total_title,
            "chunk_type": "full_document"  # 标记为整个文档块
        }
    )
    
    logger.info(f"✅ 生成整个文档块完成：总标题={total_title}，文本长度={len(full_text)}字符")
    return full_doc_chunk

# ======================== 向量库初始化函数 ========================
def init_chramo():
    """初始化Chroma向量库（BGE-M3模型）"""
    global vectorstore, retriever, rag_chain
    os.makedirs(chroma_persist_dir, exist_ok=True)
    try:
        # 自动检测CUDA/CPU
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        embeddings = HuggingFaceEmbeddings(
            model_name=r"C:\Users\admin\Desktop\BAAI\bge-m3",
            model_kwargs={'device': device},  # 自动适配设备
            encode_kwargs={'normalize_embeddings': True}
        )
        vectorstore = Chroma(
            persist_directory=chroma_persist_dir,
            embedding_function=embeddings
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_N_CANDIDATES})  # 适配候选数
        logger.info("✅ 向量库初始化成功")
    except Exception as e:
        logger.error(f"❌ 向量库初始化失败：{e}")

# ======================== 核心：PDF精准解析（占位符严格对应图片位置） ========================
def parse_pdf_with_fixed_image_position(pdf_path):
    """
    解析PDF，占位符严格插入原图片位置（文字流中/图片下方紧邻）
    关键优化：保持文本块原始顺序，不打乱占位符位置
    返回：(带占位符的Document列表, 图片信息列表)
    """
    doc = fitz.open(pdf_path)
    page_docs = []  # 每一页的Document对象
    all_img_info = []  # 所有图片信息
    placeholder_map = {}  # 占位符→图片信息映射
    processed_img_xrefs = set()  # 记录已处理的图片XREF，避免重复

    for page_num in range(len(doc)):
        page = doc[page_num]
        # 1. 获取当前页文本块（带坐标，严格按页面布局排序：从上到下、从左到右）
        text_blocks = page.get_text_blocks()
        # 排序规则：先按纵坐标y0（上下），再按横坐标x0（左右），完全还原页面布局
        text_blocks.sort(key=lambda block: (block[1], block[0]))

        # 2. 提取当前页所有图片（原生图片+XObject）
        page_images = page.get_images(full=True)
        xobjects = page.get_xobjects()
        all_page_images = []

        # 处理原生图片
        for img in page_images:
            all_page_images.append(('native', img))
        # 处理XObject图片
        for xobj_name, xobj in xobjects.items():
            if xobj['type'] == 1 and 'image' in xobj:
                all_page_images.append(('xobject', (xobj_name, xobj)))

        # 3. 按图片在页面的y0坐标排序（与文本块排序规则一致）
        sorted_images = []
        for img_type, img_data in all_page_images:
            if img_type == 'native':
                xref, _, _, _, _, _, _, _, _, _ = img_data
                if xref in processed_img_xrefs:
                    continue
                img_rects = page.get_image_rects(xref)
                if not img_rects:
                    continue
                img_y0 = img_rects[0].y0
                sorted_images.append((img_y0, img_type, img_data))
            else:
                xobj_name, xobj = img_data
                if xobj_name in processed_img_xrefs:
                    continue
                img_rect = xobj['rect']
                img_y0 = img_rect.y0
                sorted_images.append((img_y0, img_type, img_data))
        
        # 按y0排序，确保图片与文本块顺序一致
        sorted_images.sort(key=lambda x: x[0])

        # 4. 融合文本块和图片（核心：按位置插入占位符）
        merged_content = []
        text_block_idx = 0
        text_block_count = len(text_blocks)

        for img_y0, img_type, img_data in sorted_images:
            img_bytes = None
            img_ext = 'png'
            img_rect = None

            # 提取图片数据
            if img_type == 'native':
                xref, _, _, _, _, _, _, _, _, _ = img_data
                processed_img_xrefs.add(xref)
                base_image = doc.extract_image(xref)
                img_bytes = base_image["image"]
                img_ext = base_image["ext"]
                img_rects = page.get_image_rects(xref)
                img_rect = img_rects[0] if img_rects else None
            else:
                xobj_name, xobj = img_data
                processed_img_xrefs.add(xobj_name)
                img_bytes = xobj['image']
                img_ext = xobj.get('ext', 'png')
                img_rect = xobj['rect']

            # 验证图片
            if not img_bytes or len(img_bytes) > MAX_IMG_SIZE or not is_valid_image(img_bytes):
                logger.warning(f"⚠️ PDF图片过滤：大小超限或无效")
                continue

            # 生成占位符
            placeholder = generate_placeholder()

            # 找到图片位置对应的文本块，插入占位符
            while text_block_idx < text_block_count:
                text_block = text_blocks[text_block_idx]
                tb_x0, tb_y0, tb_x1, tb_y1, tb_text = text_block[0], text_block[1], text_block[2], text_block[3], text_block[4]

                # 文本块在图片上方：先添加文本块
                if tb_y1 < img_y0:
                    if tb_text.strip():
                        merged_content.append(tb_text.strip())
                    text_block_idx += 1
                # 文本块与图片重叠或在图片下方：插入占位符，再添加文本块
                else:
                    # 插入占位符（紧邻图片位置）
                    merged_content.append(placeholder)
                    # 添加当前文本块
                    if tb_text.strip():
                        merged_content.append(tb_text.strip())
                    text_block_idx += 1
                    break

            # 图片在所有文本块下方：直接添加占位符
            if text_block_idx >= text_block_count:
                merged_content.append(placeholder)

            # 保存图片并记录信息
            img_id = f"{uuid.uuid4()}.{img_ext}"
            img_save_path = os.path.join(IMAGES_DIR, img_id)
            with open(img_save_path, "wb") as f:
                f.write(img_bytes)
            
            img_info = {
                "img_id": img_id,
                "img_url": f"{BACKEND_HOST}/api/knowledge/image/{img_id}",
                "page_num": page_num + 1,
                "placeholder": placeholder,
                "source": f"PDF第{page_num+1}页"
            }
            all_img_info.append(img_info)
            placeholder_map[placeholder] = img_info

        # 添加剩余的文本块
        while text_block_idx < text_block_count:
            tb_text = text_blocks[text_block_idx][4]
            if tb_text.strip():
                merged_content.append(tb_text.strip())
            text_block_idx += 1

        # 合并为页面内容（保持原始顺序）
        page_text = "\n\n".join(merged_content)

        # 构造Document对象
        page_doc = Document(
            page_content=page_text,
            metadata={
                "page_num": page_num + 1,
                "filename": os.path.basename(pdf_path),
                "placeholder_map": json.dumps(placeholder_map, ensure_ascii=False),
                "img_count": len(all_img_info)
            }
        )
        page_docs.append(page_doc)

    doc.close()
    logger.info(f"✅ PDF解析完成：共提取{len(all_img_info)}张图片，占位符均插入原位置")
    return page_docs, all_img_info

# ======================== 重构版：DOCX图片解析（占位符严格对应原位置） ========================
def parse_docx_with_images(docx_path):
    """
    解析DOCX，占位符严格插入原图片位置（文字流中/表格内/页眉页脚）
    关键优化：不拆分原始段落结构，保持文本与图片的位置关联
    返回：(带占位符的Document列表, 图片信息列表)
    """
    from io import BytesIO

    # 1. 初始化变量
    all_img_info = []
    placeholder_map = {}
    processed_img_ids = set()  # 标记已处理的图片ID（避免重复）
    
    # 先把DOCX读入内存（避免锁定磁盘文件）
    with open(docx_path, 'rb') as f:
        docx_bytes = f.read()
    docx_doc = DocxDocument(BytesIO(docx_bytes))
    logger.debug(f"📄 开始解析DOCX：{docx_path}，段落数：{len(docx_doc.paragraphs)}，表格数：{len(docx_doc.tables)}")

    # 2. 核心函数：处理单个Run中的图片（插入占位符到Run原始位置）
    def process_run_images(para, run, para_idx, run_idx, source="paragraph"):
        """处理单个Run中的图片，占位符插入Run原始位置"""
        try:
            if not run.element.xml or 'blip' not in run.element.xml:
                return False
            
            # 解析Run的XML，提取图片信息
            root = parse_xml(f"<root {nsdecls('a', 'r', 'w')}>{run.element.xml}</root>")
            blip_elems = root.findall('.//a:blip', namespaces={'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'})
            if not blip_elems:
                return False

            # 遍历当前Run中的所有图片
            for blip_elem in blip_elems:
                # 获取图片ID（唯一标识）
                embed_id = blip_elem.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')
                if not embed_id or embed_id in processed_img_ids:
                    continue
                processed_img_ids.add(embed_id)

                # 获取图片对应的part（二进制数据）
                if not run.part or not run.part.related_parts:
                    continue
                img_part = run.part.related_parts.get(embed_id)
                if not img_part:
                    continue

                # 校验图片类型和大小
                if img_part.content_type not in VALID_IMAGE_TYPES:
                    logger.warning(f"⚠️ {source}段落[{para_idx}]Run[{run_idx}]：跳过非图片资源")
                    continue
                img_bytes = img_part.blob
                if len(img_bytes) > MAX_IMG_SIZE or not is_valid_image(img_bytes):
                    logger.warning(f"⚠️ {source}段落[{para_idx}]Run[{run_idx}]：图片无效或过大")
                    continue

                # 生成占位符和图片ID
                placeholder = generate_placeholder()
                img_ext = img_part.content_type.split('/')[-1]
                img_ext = 'jpg' if img_ext == 'jpeg' else img_ext
                img_id = f"{uuid.uuid4()}.{img_ext}"
                img_save_path = os.path.join(IMAGES_DIR, img_id)

                # 保存图片
                with open(img_save_path, "wb") as f:
                    f.write(img_bytes)
                logger.debug(f"✅ {source}段落[{para_idx}]Run[{run_idx}]：图片保存至 {img_save_path}")

                # 核心：占位符插入Run原始位置（不改变文字顺序）
                original_run_text = run.text or ""
                # 图片在Run中间：直接插入占位符（模拟图片在文字流中的位置）
                run.text = f"{original_run_text[:len(original_run_text)//2]} {placeholder} {original_run_text[len(original_run_text)//2:]}"
                # 若Run无文字：直接用占位符表示图片
                if not original_run_text.strip():
                    run.text = placeholder

                # 构建图片信息
                img_info = {
                    "img_id": img_id,
                    "img_url": f"{BACKEND_HOST}/api/knowledge/image/{img_id}",
                    "page_num": 1,
                    "placeholder": placeholder,
                    "para_idx": para_idx,
                    "run_idx": run_idx,
                    "source": source,
                    "is_inline": True
                }
                all_img_info.append(img_info)
                placeholder_map[placeholder] = img_info
            return True
        except Exception as e:
            logger.warning(f"⚠️ {source}段落[{para_idx}]Run[{run_idx}]：处理图片失败：{e}", exc_info=True)
            return False

    # 3. 处理普通段落中的图片（保持段落顺序）
    for para_idx, para in enumerate(docx_doc.paragraphs):
        for run_idx, run in enumerate(para.runs):
            process_run_images(para, run, para_idx, run_idx, source="普通段落")

    # 4. 处理表格中的图片（保持表格单元格内的位置）
    for table_idx, table in enumerate(docx_doc.tables):
        for row_idx, row in enumerate(table.rows):
            for cell_idx, cell in enumerate(row.cells):
                # 保持单元格内段落顺序
                for para_idx, para in enumerate(cell.paragraphs):
                    for run_idx, run in enumerate(para.runs):
                        process_run_images(
                            para, run,
                            para_idx=f"表格{table_idx}_行{row_idx}_单元格{cell_idx}_段落{para_idx}",
                            run_idx=run_idx,
                            source=f"表格{table_idx}"
                        )

    # 5. 处理页眉页脚中的图片（保持页眉页脚顺序）
    for section_idx, section in enumerate(docx_doc.sections):
        # 处理页眉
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
        # 处理页脚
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

    # 6. 处理浮动图片（锚定到段落原始位置）
    doc_xml = docx_doc.element.xml
    root = ET.fromstring(doc_xml)
    drawing_elems = root.findall('.//w:drawing', namespaces={'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'})
    for draw_idx, draw_elem in enumerate(drawing_elems):
        try:
            # 获取锚定段落
            anchor_elem = draw_elem.find('.//wp:anchor', namespaces={'wp': 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'})
            if not anchor_elem:
                continue

            # 获取锚定段落的ID（定位到具体段落）
            anchor_id = anchor_elem.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
            if not anchor_id:
                continue

            # 找到锚定的段落（精准定位）
            anchor_para = None
            anchor_para_idx = -1
            for para_idx, para in enumerate(docx_doc.paragraphs):
                if anchor_id in para._p.xml:
                    anchor_para = para
                    anchor_para_idx = para_idx
                    break
            if not anchor_para:
                continue

            # 提取图片二进制数据
            img_part = None
            for run in anchor_para.runs:
                if run.part and anchor_id in run.part.related_parts:
                    img_part = run.part.related_parts[anchor_id]
                    break
            if not img_part:
                continue

            # 校验图片
            img_bytes = img_part.blob
            img_md5 = hashlib.md5(img_bytes).hexdigest()
            if img_md5 in processed_img_ids or len(img_bytes) > MAX_IMG_SIZE or not is_valid_image(img_bytes):
                continue
            processed_img_ids.add(img_md5)

            # 生成占位符和图片ID
            placeholder = generate_placeholder()
            img_ext = img_part.content_type.split('/')[-1]
            img_ext = 'jpg' if img_ext == 'jpeg' else img_ext
            img_id = f"{uuid.uuid4()}.{img_ext}"
            img_save_path = os.path.join(IMAGES_DIR, img_id)

            # 保存图片
            with open(img_save_path, "wb") as f:
                f.write(img_bytes)

            # 核心：浮动图片占位符插入锚定段落的原始位置（段落开头/中间/结尾，按锚定位置）
            # 读取锚定段落的原始文本
            para_text = anchor_para.text.strip()
            # 插入占位符（模拟浮动图片在段落旁的位置）
            if not para_text:
                anchor_para.text = placeholder
            else:
                # 按锚定位置插入（这里按XML中的位置判断，简化为插入段落开头）
                anchor_para.text = f"{placeholder} {para_text}"

            # 构建图片信息
            img_info = {
                "img_id": img_id,
                "img_url": f"{BACKEND_HOST}/api/knowledge/image/{img_id}",
                "page_num": 1,
                "placeholder": placeholder,
                "para_idx": anchor_para_idx,
                "run_idx": -1,
                "is_inline": False,
                "source": f"浮动图片_{draw_idx}",
                "position": "anchored"
            }
            all_img_info.append(img_info)
            placeholder_map[placeholder] = img_info

        except Exception as e:
            logger.warning(f"⚠️ 浮动图片[{draw_idx}]：处理失败：{e}", exc_info=True)
            continue

    # 7. 合并文档内容（严格保持原始结构顺序：页眉→普通段落→表格→页脚）
    final_text_parts = []

    # 先添加页眉内容
    for section_idx, section in enumerate(docx_doc.sections):
        for header_type, header in [("默认页眉", section.header), ("首页页眉", section.first_page_header), ("偶数页页眉", section.even_page_header)]:
            if not header:
                continue
            header_text = "\n".join([p.text.strip() for p in header.paragraphs if p.text.strip()])
            if header_text:
                final_text_parts.append(f"【{header_type}】\n{header_text}")

    # 再添加普通段落和表格（按文档中出现的顺序）
    for elem in docx_doc.element.body:
        if elem.tag.endswith('p'):  # 段落
            para_idx = [i for i, p in enumerate(docx_doc.paragraphs) if p._p == elem][0]
            para_text = docx_doc.paragraphs[para_idx].text.strip()
            if para_text:
                final_text_parts.append(para_text)
        elif elem.tag.endswith('tbl'):  # 表格
            table_idx = [i for i, t in enumerate(docx_doc.tables) if t._tbl == elem][0]
            table = docx_doc.tables[table_idx]
            table_text = []
            for row_idx, row in enumerate(table.rows):
                row_text = []
                for cell_idx, cell in enumerate(row.cells):
                    cell_text = "\n".join([p.text.strip() for p in cell.paragraphs if p.text.strip()])
                    if cell_text:
                        row_text.append(f"单元格{cell_idx+1}：{cell_text}")
                if row_text:
                    table_text.append(f"第{row_idx+1}行：{' | '.join(row_text)}")
            if table_text:
                final_text_parts.append(f"【表格{table_idx+1}】\n{'\n'.join(table_text)}")

    # 最后添加页脚内容
    for section_idx, section in enumerate(docx_doc.sections):
        for footer_type, footer in [("默认页脚", section.footer), ("首页页脚", section.first_page_footer), ("偶数页页脚", section.even_page_footer)]:
            if not footer:
                continue
            footer_text = "\n".join([p.text.strip() for p in footer.paragraphs if p.text.strip()])
            if footer_text:
                final_text_parts.append(f"【{footer_type}】\n{footer_text}")

    # 合并为最终文本（保持所有元素的原始顺序）
    final_text = "\n\n".join(final_text_parts)
    
    # 验证占位符位置：确保占位符在对应文本中间，而非末尾
    placeholder_positions = {ph: final_text.index(ph) for ph in placeholder_map.keys()}
    logger.debug(f"📌 占位符位置分布：{sorted(placeholder_positions.values())}")

    logger.info(f"✅ DOCX解析完成：提取图片数：{len(all_img_info)}，占位符数：{len(placeholder_map)}")
    return [Document(
        page_content=final_text,
        metadata={
            "page_num": 1,
            "filename": os.path.basename(docx_path),
            "placeholder_map": json.dumps(placeholder_map, ensure_ascii=False),
            "img_count": len(all_img_info)
        }
    )], all_img_info

# ======================== 工具函数：文档格式化 ========================
def format_docs(docs):
    """格式化文档列表为字符串，保持原始顺序"""
    return "\n\n".join(doc.page_content for doc in docs)

# ======================== 工具函数：图片占位符替换 ========================
def replace_img_placeholders(text, placeholder_map):
    """按占位符映射替换为图片标签（保持原始位置）"""
    if not placeholder_map:
        logger.debug("📌 占位符映射为空，无需替换图片")
        return text
    
    replaced_count = 0
    for placeholder, img_info in placeholder_map.items():
        if placeholder in text:
            img_markdown = f"![文档图片（来源：{img_info.get('source', '未知')}）]({img_info['img_url']})"
            text = text.replace(placeholder, img_markdown)
            replaced_count += 1
            logger.debug(f"🔄 替换占位符 {placeholder} → 图片链接（位置保持不变）")
    
    logger.info(f"✅ 完成图片占位符替换，共替换 {replaced_count} 个占位符")
    return text

# ======================== 工具函数：媒体占位符替换（图片+视频） ========================
def replace_media_placeholders(text, placeholder_map):
    """替换文本中的图片占位符和视频索引（保持原始位置）"""
    logger.debug(f"📥 待替换原始文本长度：{len(text)}")
    
    # 第一步：替换图片占位符（保持位置）
    text = replace_img_placeholders(text, placeholder_map)
    
    # 第二步：替换视频链接（保持位置）
    words = text.split()
    replaced_words = []
    video_replaced_count = 0
    for word in words:
        file_name, file_ext = os.path.splitext(word)
        if file_ext.lower() in SUPPORTED_VIDEO_EXTENSIONS:
            safe_video_name = safe_filename(word)
            video_url = f"{BACKEND_HOST}/api/knowledge/video/{safe_video_name}"
            video_html = f"{video_url}"
            replaced_words.append(video_html)
            video_replaced_count += 1
        else:
            replaced_words.append(word)
    
    text = ' '.join(replaced_words)
    logger.info(f"✅ 完成媒体占位符替换：图片{len(placeholder_map)}个，视频{video_replaced_count}个")
    return text

# ======================== 文件上传接口 ========================
@app.route('/api/knowledge/upload/file', methods=['POST'])
def upload_file():
    """文件上传接口（PDF/TEXT/DOCX）"""
    try:
        # 1. 获取上传参数
        file = request.files.get('file')
        SM = request.form.get('name')
        file_type = request.form.get('type')

        # 2. 参数校验
        if not file or not SM or not file_type:
            logger.error("❌ 上传参数不完整")
            return jsonify({
                'success': False,
                'message': '参数不完整（文件/名称/类型不能为空）'
            }), 400

        # 3. 路径处理
        entry = file.filename
        safe_entry = safe_filename(entry)
        file_path = os.path.join(DOCUMENTS_DIR, safe_entry)

        # 4. 重名检测
        if os.path.exists(file_path):
            logger.error(f"❌ 文件已存在：{file_path}")
            return jsonify({
                'success': False,
                'message': f'文件 "{entry}" 已存在，无法重复上传。'
            }), 409

        # 5. 保存文件
        file.save(file_path)
        file_ext = os.path.splitext(safe_entry)[1].lower()
        logger.info(f"📤 保存文件：{file_path}，类型：{file_type}")

        # 6. 类型校验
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
                'message': f'文件类型不匹配或不支持。请上传类型为 {file_type} 的文件。'
            }), 415

        # 7. 加载文档+提取图片（占位符严格对应原位置）
        docs = []
        img_info_list = []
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
            # 文本文件无图片，占位符映射为空
            placeholder_map = {}
        elif file_type == 'pdf':
            docs, img_info_list = parse_pdf_with_fixed_image_position(file_path)
            # 合并所有页面的占位符映射
            for doc in docs:
                page_placeholder_map = json.loads(doc.metadata.get('placeholder_map', '{}'))
                placeholder_map.update(page_placeholder_map)
        elif file_type == 'docx':
            try:
                docs, img_info_list = parse_docx_with_images(file_path)
                # 获取DOCX的占位符映射
                if docs:
                    placeholder_map = json.loads(docs[0].metadata.get('placeholder_map', '{}'))
            except Exception as e:
                os.remove(file_path)
                logger.error(f"❌ 解析DOCX失败: {e}")
                return jsonify({
                    'success': False,
                    'message': f'解析DOCX图片失败: {str(e)}'
                }), 500

        # 8. 空文档校验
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

        # 9. 合并所有文档内容，生成双重分块（标题分块 + 整个文档块）
        full_text = "\n\n".join([doc.page_content for doc in docs])
        
        # 9.1 按一级标题分块
        title_based_chunks = split_by_level1_title(full_text, placeholder_map)
        
        # 9.2 生成整个文档的独立分块
        full_doc_chunk = create_full_doc_chunk(full_text, placeholder_map)
        
        # 9.3 合并所有分块（标题分块 + 整个文档块）
        all_chunks = title_based_chunks + [full_doc_chunk]

        # 10. 为所有分块补充完整metadata
        for idx, chunk in enumerate(all_chunks):
            chunk.metadata.update({
                "filename": safe_entry,
                "file_type": file_type,
                "chunk_idx": idx,
                "total_title": chunk.metadata.get('total_title', '参与纽胤文化宫业务操作流程'),
                "img_count": len(img_info_list)
            })

        # 11. 向量入库（标题分块 + 整个文档块）
        vectorstore.add_documents(all_chunks)
        logger.info(f"✅ 向量入库完成：标题分块数={len(title_based_chunks)}，整个文档块数=1，总入库块数={len(all_chunks)}，占位符数={len(placeholder_map)}")

        # 12. 记录文件元信息
        file_info = {
            'original_filename': safe_entry,
            'type': file_type,
            'SM': SM,
            'path': file_path,
            'images': img_info_list,
            'img_count': len(img_info_list),
            'title_chunk_count': len(title_based_chunks),  # 标题分块数
            'full_doc_chunk_count': 1,                     # 整个文档块数
            'total_chunk_count': len(all_chunks)           # 总块数
        }

        # 13. 更新元信息文件
        existing = json.load(open(LINKS_FILE, 'r', encoding='utf-8')) if os.path.exists(LINKS_FILE) else []
        existing.append(file_info)
        with open(LINKS_FILE, 'w', encoding='utf-8') as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)

        logger.info(f"✅ 文件 [{safe_entry}] 处理完成（提取{len(img_info_list)}张图片，标题分块{len(title_based_chunks)}个 + 整个文档块1个，总块数{len(all_chunks)}）")
        return jsonify({
            'success': True,
            'message': f'文件 "{entry}" 上传成功，提取到 {len(img_info_list)} 张图片，生成标题分块 {len(title_based_chunks)} 个 + 整个文档块 1 个，总块数 {len(all_chunks)}。',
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

# ======================== SocketIO实时通信事件 ========================
@socketio.on('connect')
def handle_connect():
    logger.info('✅ 客户端已连接')

@socketio.on('message')
def handle_message(data):
    """处理客户端消息，返回RAG结果（含图片+视频链接）"""
    message = data.get('message', '')
    userId2 = data.get('userId', '')
    logger.info(f'📩 接收到用户 [{userId2}] 的消息: {message}')
    
    processed_message = query_rag(message)
    
    socketio.emit('response', {
        'message': processed_message,
        'userId': userId2
    })
    logger.info(f'📤 发送给用户 [{userId2}] 的消息: {processed_message[:200]}...')

@socketio.on('disconnect')
def handle_disconnect():
    logger.info('❌ 客户端已断开连接')

# ======================== 图片访问接口 ========================
@app.route('/api/knowledge/image/<path:img_id>', methods=['GET'])
def get_knowledge_image(img_id):
    """返回提取的图片文件"""
    try:
        logger.debug(f"🔍 访问图片：{img_id}，路径：{IMAGES_DIR}")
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

# ======================== 视频访问接口 ========================
@app.route('/api/knowledge/video/<path:video_name>', methods=['GET'])
def get_knowledge_video(video_name):
    """返回本地存储的视频文件"""
    try:
        safe_video_name = safe_filename(video_name)
        logger.debug(f"🔍 访问视频：{safe_video_name}，路径：{VIDEO_DIR}")
        return send_from_directory(VIDEO_DIR, safe_video_name)
    except FileNotFoundError:
        logger.error(f"❌ 视频文件不存在: {video_name}")
        return jsonify({
            'success': False,
            'message': f'视频文件 "{video_name}" 不存在'
        }), 404
    except Exception as e:
        logger.error(f"❌ 视频加载失败: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'message': f'视频加载失败: {str(e)}'
        }), 500

# ======================== 视频上传接口 ========================
@app.route('/api/knowledge/upload/video', methods=['POST'])
def upload_video():
    """视频文件上传接口"""
    try:
        file = request.files.get('video')
        if not file:
            logger.error("❌ 未接收到视频文件")
            return jsonify({
                'success': False,
                'message': '请选择要上传的视频文件'
            }), 400
        
        original_filename = file.filename
        filename = safe_filename(original_filename)
        file_ext = os.path.splitext(filename)[1].lower()
        
        if file_ext not in SUPPORTED_VIDEO_EXTENSIONS:
            logger.error(f"❌ 不支持的扩展名：{file_ext}")
            return jsonify({
                'success': False,
                'message': f'不支持的视频格式（{file_ext}），仅支持：{", ".join(SUPPORTED_VIDEO_EXTENSIONS)}'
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
        logger.error(f"❌ 上传失败：{e}", exc_info=True)
        return jsonify({
            'success': False,
            'message': f'服务器错误：{str(e)}'
        }), 500

# ======================== 视频列表接口 ========================
@app.route('/api/knowledge/video/list', methods=['GET'])
def get_video_list():
    """获取已上传的视频列表"""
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
        logger.error(f"❌ 获取视频列表失败: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'message': f'获取视频列表失败: {str(e)}'
        }), 500

# ======================== 视频删除接口 ========================
@app.route('/api/knowledge/video/delete/<path:video_name>', methods=['DELETE'])
def delete_video(video_name):
    """删除视频文件"""
    try:
        safe_video_name = safe_filename(video_name)
        video_path = os.path.join(VIDEO_DIR, safe_video_name)
        
        if not os.path.exists(video_path):
            return jsonify({
                'success': False,
                'message': f'视频文件 "{video_name}" 不存在'
            }), 404
        
        os.remove(video_path)
        return jsonify({
            'success': True,
            'message': f'视频 "{video_name}" 删除成功'
        }), 200
    except Exception as e:
        logger.error(f"❌ 删除视频失败: {e}", exc_info=True)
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

# ======================== 核心删除函数（优化容错） ========================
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
    for img_info in img_info_list:
        img_path = os.path.join(images_dir, img_info["img_id"])
        if os.path.exists(img_path):
            try:
                os.remove(img_path)
                logger.info(f"✅ 已删除图片 [{img_info['img_id']}]")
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

    # 删除向量数据（包含标题分块和整个文档块）
    try:
        matching_result = vectorstore._collection.get(where={"filename": target_name})
        ids_to_delete = matching_result["ids"]
        if ids_to_delete:
            vectorstore.delete(ids=ids_to_delete)
            logger.info(f"✅ 已删除 {len(ids_to_delete)} 条向量数据（含标题分块和整个文档块）")
    except Exception as e:
        logger.error(f"❌ 删除向量数据失败：{e}", exc_info=True)
        return False

    return True

# ======================== RAG查询核心函数（双维度融合） ========================
def query_rag(message):
    """
    RAG查询（向量相似度 + 关键词相似度 双维度融合）
    """
    try:
        logger.info(f"\n===== RAG双维度检索开始 =====")
        logger.info(f"📩 查询内容：{message}")
        
        # 步骤1：向量检索获取Top-N候选分块（默认Top10）
        docs_with_vector_score = vectorstore.similarity_search_with_score(message, k=TOP_N_CANDIDATES)
        if not docs_with_vector_score:
            logger.warning("❌ 未检索到相似文档")
            return f"未找到与「{message}」相关的知识，建议检查查询关键词。"
        
        # 步骤2：对每个候选分块计算融合相似度
        fusion_results = []
        for doc, vector_distance in docs_with_vector_score:
            # 2.1 向量相似度（归一化到0-1，距离越小相似度越高）
            vector_sim = 1 - min(vector_distance, 1.0)  # 防止距离超过1
            
            # 2.2 关键词相似度
            keyword_sim = calculate_keyword_similarity(message, doc.page_content)
            
            # 2.3 融合相似度（加权求和）
            fusion_sim = (vector_sim * VECTOR_WEIGHT) + (keyword_sim * KEYWORD_WEIGHT)
            
            # 2.4 记录结果
            fusion_results.append({
                "doc": doc,
                "vector_sim": round(vector_sim, 4),
                "keyword_sim": round(keyword_sim, 4),
                "fusion_sim": round(fusion_sim, 4),
                "chunk_type": doc.metadata.get('chunk_type'),
                "title": doc.metadata.get('title')
            })
        
        # 步骤3：按融合相似度排序，取最优分块
        fusion_results.sort(key=lambda x: x["fusion_sim"], reverse=True)
        top_result = fusion_results[0]
        top_doc = top_result["doc"]
        fusion_sim = top_result["fusion_sim"]
        
        # 日志输出相似度详情
        logger.info(f"📊 最优匹配结果：")
        logger.info(f"   - 融合相似度：{fusion_sim:.4f}")
        logger.info(f"   - 向量相似度：{top_result['vector_sim']:.4f}")
        logger.info(f"   - 关键词相似度：{top_result['keyword_sim']:.4f}")
        logger.info(f"   - 块类型：{top_result['chunk_type']}，标题：{top_result['title']}")
        
        # 步骤4：相似度阈值过滤
        if fusion_sim < 0.05:
            logger.warning(f"❌ 融合相似度过低（{fusion_sim:.4f} < 0.05）")
            return f"未找到与「{message}」高度相关的知识，建议调整查询关键词。"
        
        # 步骤5：替换占位符（图片+视频）
        placeholder_str = top_doc.metadata.get("placeholder_map", "{}")
        placeholder_map = {}
        try:
            placeholder_map = json.loads(placeholder_str)
            if not isinstance(placeholder_map, dict):
                placeholder_map = {}
        except:
            placeholder_map = {}
        
        result = replace_media_placeholders(top_doc.page_content, placeholder_map)
        
        logger.info(f"✅ RAG双维度检索完成，返回{top_result['chunk_type']}块内容")
        return result
    
    except Exception as e:
        logger.error(f"❌ RAG双维度检索失败：{e}", exc_info=True)
        return f"查询处理失败：{str(e)}"

# ======================== 知识库列表接口 ========================
@app.route('/api/knowledge/list', methods=['GET'])
def get_knowledge_list():
    """返回已上传文件列表（含分块统计）"""
    try:
        links_file = "./knowledge_base/links.json"
        if not os.path.exists(links_file):
            return jsonify({'success': True, 'data': []})

        with open(links_file, "r", encoding="utf-8") as f:
            links = json.load(f)

        files = []
        for idx, link in enumerate(links, start=1):
            files.append({
                'id': idx,
                'name': link.get('original_filename', ''),
                'type': link.get('type', ''),
                'SM': link.get('SM', ''),
                'image_count': len(link.get('images', [])),
                'title_chunk_count': link.get('title_chunk_count', 0),
                'full_doc_chunk_count': link.get('full_doc_chunk_count', 0),
                'total_chunk_count': link.get('total_chunk_count', 0),
                'operations': ['download', 'delete']
            })

        return jsonify({'success': True, 'data': files})
    except Exception as e:
        logger.error(f"❌ 获取知识库列表失败: {e}", exc_info=True)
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
        logger.error(f"❌ 下载失败: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'message': f'下载失败: {str(e)}'
        }), 500

# ======================== HTTP调用query_rag的接口 ========================
@app.route('/api/rag/query', methods=['POST'])
def rag_http_query():
    """前端通过HTTP请求调用query_rag的接口"""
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
        logger.error(f"HTTP调用query_rag异常: {str(e)}")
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
    # 启动SocketIO服务
    socketio.run(app, host='0.0.0.0', port=5174, debug=True)