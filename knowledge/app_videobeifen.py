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
# 配置最大上a传文件大小（100MB）
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

# ======================== 常量定义 ========================
# 支持的视频格式（带点）
SUPPORTED_VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.wmv', '.flv', '.mkv', '.webm']
# 后端服务地址（用于生成媒体链接）
BACKEND_HOST = "http://192.168.110.110:5174"
# 新增：图片大小限制（5MB）
MAX_IMG_SIZE = 5 * 1024 * 1024  # 5MB
# 新增：有效图片类型
VALID_IMAGE_TYPES = {'image/png', 'image/jpeg', 'image/jpg', 'image/gif', 'image/bmp'}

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
        retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
        logger.info("✅ 向量库初始化成功")
    except Exception as e:
        logger.error(f"❌ 向量库初始化失败：{e}")

# ======================== 核心：PDF精准解析（图片固定在文字下方） ========================
def parse_pdf_with_fixed_image_position(pdf_path):
    """
    解析PDF，将图片占位符精准插入到「PDF中图片原始位置的文字下方」
    返回：(带占位符的Document列表, 图片信息列表)
    """
    doc = fitz.open(pdf_path)
    page_docs = []  # 每一页的Document对象
    all_img_info = []  # 所有图片信息
    placeholder_map = {}  # 占位符→图片信息映射

    for page_num in range(len(doc)):
        page = doc[page_num]
        # 1. 获取当前页文本块（带坐标，从上到下排序）
        text_blocks = page.get_text_blocks()
        text_blocks.sort(key=lambda block: block[1])  # 按纵坐标y0排序

        # 2. 处理当前页所有图片
        page_images = page.get_images(full=True)
        for img_idx, img in enumerate(page_images):
            xref = img[0]
            base_image = doc.extract_image(xref)
            img_bytes = base_image["image"]
            img_ext = base_image["ext"]

            # 生成全局唯一占位符
            placeholder = f"[IMG_{len(all_img_info)}]"
            
            # 3. 获取图片坐标（下边缘）
            img_rects = page.get_image_rects(xref)
            if not img_rects:
                continue
            img_rect = img_rects[0]
            img_bottom_y = img_rect.y1  # 图片下边缘纵坐标

            # 4. 找到图片正下方第一个文字块
            target_text_idx = -1
            for idx, (x0, y0, x1, y1, text, *_) in enumerate(text_blocks):
                if y0 > img_bottom_y:  # 文字块在上边缘在图片下方
                    target_text_idx = idx
                    break

            # 5. 验证图片大小并保存
            if len(img_bytes) > MAX_IMG_SIZE:
                logger.warning(f"⚠️ PDF图片过大（{len(img_bytes)/1024/1024:.2f}MB），跳过")
                continue
                
            img_id = f"{uuid.uuid4()}.{img_ext}"
            img_save_path = os.path.join(IMAGES_DIR, img_id)
            with open(img_save_path, "wb") as f:
                f.write(img_bytes)
            
            # 6. 构建图片信息
            img_url = f"{BACKEND_HOST}/api/knowledge/image/{img_id}"
            img_info = {
                "img_id": img_id,
                "img_url": img_url,
                "page_num": page_num + 1,
                "placeholder": placeholder
            }
            all_img_info.append(img_info)
            placeholder_map[placeholder] = img_info

            # 7. 插入占位符到目标文字块末尾（文字下方）
            if target_text_idx != -1:
                target_text = text_blocks[target_text_idx][4]
                new_text = f"{target_text}\n{placeholder}"  # 换行→占位符在文字下方
                text_blocks[target_text_idx] = (
                    text_blocks[target_text_idx][0],
                    text_blocks[target_text_idx][1],
                    text_blocks[target_text_idx][2],
                    text_blocks[target_text_idx][3],
                    new_text,
                    *text_blocks[target_text_idx][5:]
                )
            else:
                # 图片在页面底部→添加到页面末尾
                text_blocks.append((
                    0, img_bottom_y + 10,
                    0, 0,
                    f"\n{placeholder}",
                    len(text_blocks), 0, 0
                ))

        # 8. 合并文本块为页面内容
        page_text = "\n\n".join([block[4] for block in text_blocks if block[4].strip()])

        # 9. 构造Document对象
        page_doc = Document(
            page_content=page_text,
            metadata={
                "page_num": page_num + 1,
                "filename": os.path.basename(pdf_path),
                "placeholder_map": json.dumps(placeholder_map, ensure_ascii=False)  # 确保中文正常序列化
            }
        )
        page_docs.append(page_doc)

    doc.close()
    return page_docs, all_img_info

# ======================== 重构版：DOCX图片解析（完全对齐PDF逻辑） ========================
# ======================== 重构版：DOCX图片解析（精准定位图片位置） ========================
def parse_docx_with_images(docx_path):
    """
    解析DOCX，精准将图片占位符插入到「图片原始位置」（被原有文字包围）：
    1. 区分inline图片（嵌入文字流）和浮动图片（锚定段落）
    2. 在图片所在的Run/段落位置直接插入占位符
    3. 保留图片前后的文字，确保占位符被原有文字包围
    返回：(带占位符的Document列表, 图片信息列表)
    """
    from io import BytesIO
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls
    import xml.etree.ElementTree as ET

    # 1. 初始化变量
    all_img_info = []
    placeholder_map = {}
    processed_img_ids = set()  # 标记已处理的图片ID（避免重复）
    
    # 先把DOCX读入内存（避免锁定磁盘文件）
    with open(docx_path, 'rb') as f:
        docx_bytes = f.read()
    docx_doc = DocxDocument(BytesIO(docx_bytes))
    logger.debug(f"📄 开始解析DOCX：{docx_path}，段落数：{len(docx_doc.paragraphs)}")

    # 2. 核心函数：获取图片在文档中的精确位置
    def get_image_exact_position(para, run, img_elem):
        """
        获取图片的精确位置信息
        返回：(para_idx, run_idx, is_inline, anchor_para_idx)
        """
        para_idx = docx_doc.paragraphs.index(para)
        run_idx = para.runs.index(run) if run in para.runs else -1
        
        # 判断是否为inline图片（嵌入文字流）
        is_inline = False
        if img_elem is not None:
            # 检查图片是否在<a:inline>标签中（inline图片）
            inline_elem = img_elem.find('.//a:inline', namespaces={'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'})
            is_inline = inline_elem is not None
        
        # 浮动图片的锚定段落（默认当前段落）
        anchor_para_idx = para_idx
        
        return {
            "para_idx": para_idx,
            "run_idx": run_idx,
            "is_inline": is_inline,
            "anchor_para_idx": anchor_para_idx,
            "para": para,
            "run": run
        }

    # 3. 处理inline图片（嵌入文字流的图片，核心修复）
    for para_idx, para in enumerate(docx_doc.paragraphs):
        for run_idx, run in enumerate(para.runs):
            try:
                # 跳过空Run或无图片的Run
                if not run.element.xml or 'blip' not in run.element.xml:
                    continue
                
                # 解析Run的XML，提取图片信息
                root = parse_xml(f"<root {nsdecls('a', 'r', 'w')}>{run.element.xml}</root>")
                blip_elems = root.findall('.//a:blip', namespaces={'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'})
                if not blip_elems:
                    continue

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
                        logger.warning(f"⚠️ 段落[{para_idx}]Run[{run_idx}]：跳过非图片资源（类型：{img_part.content_type}）")
                        continue
                    img_bytes = img_part.blob
                    if len(img_bytes) > MAX_IMG_SIZE:
                        logger.warning(f"⚠️ 段落[{para_idx}]Run[{run_idx}]：图片过大（{len(img_bytes)/1024/1024:.2f}MB），跳过")
                        continue

                    # 验证图片有效性
                    try:
                        Image.open(BytesIO(img_bytes)).verify()
                    except Exception as e:
                        logger.warning(f"⚠️ 段落[{para_idx}]Run[{run_idx}]：图片字节无效：{e}")
                        continue

                    # 生成占位符和图片ID
                    placeholder = f"[IMG_{len(all_img_info)}]"
                    img_ext = img_part.content_type.split('/')[-1]
                    img_ext = 'jpg' if img_ext == 'jpeg' else img_ext
                    img_id = f"{uuid.uuid4()}.{img_ext}"
                    img_save_path = os.path.join(IMAGES_DIR, img_id)

                    # 保存图片
                    with open(img_save_path, "wb") as f:
                        f.write(img_bytes)
                    logger.debug(f"✅ 段落[{para_idx}]Run[{run_idx}]：inline图片保存至 {img_save_path}")

                    # ========== 核心修复：在图片所在Run位置插入占位符 ==========
                    # 保留原Run的文字，在图片位置插入占位符（被文字包围）
                    original_run_text = run.text or ""
                    # 将占位符插入到当前Run的文字末尾（或中间，保持文字流）
                    # 如果Run只有图片无文字，直接用占位符替换；否则追加到文字后
                    if original_run_text.strip() == "":
                        run.text = placeholder  # 纯图片Run → 替换为占位符
                    else:
                        run.text = f"{original_run_text} {placeholder} "  # 文字+图片 → 占位符插入文字中
                    logger.debug(f"🔖 段落[{para_idx}]Run[{run_idx}]：占位符插入到文字流中，原文字：{original_run_text[:50]}...")

                    # 构建图片信息（记录精确位置）
                    img_info = {
                        "img_id": img_id,
                        "img_url": f"{BACKEND_HOST}/api/knowledge/image/{img_id}",
                        "page_num": 1,
                        "placeholder": placeholder,
                        "para_idx": para_idx,
                        "run_idx": run_idx,
                        "is_inline": True,
                        "position": "inline"  # 标记为行内图片
                    }
                    all_img_info.append(img_info)
                    placeholder_map[placeholder] = img_info

            except Exception as e:
                logger.warning(f"⚠️ 段落[{para_idx}]Run[{run_idx}]：处理inline图片失败：{e}", exc_info=True)
                continue

    # 4. 处理浮动图片（锚定到段落的图片）
    # 遍历文档中的所有浮动图片（通过XML解析）
    doc_xml = docx_doc.element.xml
    root = ET.fromstring(doc_xml)
    # 查找所有浮动图片的锚定位置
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

            # 找到锚定的段落
            anchor_para_idx = -1
            for para_idx, para in enumerate(docx_doc.paragraphs):
                if anchor_id in para._p.xml:
                    anchor_para_idx = para_idx
                    break
            if anchor_para_idx == -1:
                continue

            # 提取图片二进制数据（通过关系ID）
            img_part = None
            for para in docx_doc.paragraphs:
                for run in para.runs:
                    if run.part and anchor_id in run.part.related_parts:
                        img_part = run.part.related_parts[anchor_id]
                        break
                if img_part:
                    break
            if not img_part:
                continue

            # 校验图片（避免重复处理）
            img_bytes = img_part.blob
            img_md5 = hashlib.md5(img_bytes).hexdigest()
            if img_md5 in processed_img_ids:
                continue
            processed_img_ids.add(img_md5)

            if len(img_bytes) > MAX_IMG_SIZE:
                logger.warning(f"⚠️ 浮动图片[{draw_idx}]：图片过大，跳过")
                continue
            try:
                Image.open(BytesIO(img_bytes)).verify()
            except Exception as e:
                logger.warning(f"⚠️ 浮动图片[{draw_idx}]：图片无效：{e}")
                continue

            # 生成占位符和图片ID
            placeholder = f"[IMG_{len(all_img_info)}]"
            img_ext = img_part.content_type.split('/')[-1]
            img_ext = 'jpg' if img_ext == 'jpeg' else img_ext
            img_id = f"{uuid.uuid4()}.{img_ext}"
            img_save_path = os.path.join(IMAGES_DIR, img_id)

            # 保存图片
            with open(img_save_path, "wb") as f:
                f.write(img_bytes)
            # logger.debug(f"✅ 浮动图片[{draw_idx}]：保存至 {img_save_path}，锚定段落[{anchor_para_idx}]")

            # ========== 核心修复：在锚定段落位置插入占位符 ==========
            anchor_para = docx_doc.paragraphs[anchor_para_idx]
            # 在锚定段落的末尾插入占位符（或开头，根据锚定位置）
            # 保留原有文字，占位符插入到图片锚定的位置
            if anchor_para.text.strip() == "":
                anchor_para.text = placeholder  # 空段落 → 直接插入
            else:
                # 非空段落 → 在段落中间/末尾插入（保持文字包围）
                # 这里选择在段落文字末尾插入，也可以根据锚定位置调整到开头
                anchor_para.text = f"{anchor_para.text} {placeholder} "
            logger.debug(f"🔖 浮动图片[{draw_idx}]：占位符插入到锚定段落[{anchor_para_idx}]，文字：{anchor_para.text[:50]}...")

            # 构建图片信息
            img_info = {
                "img_id": img_id,
                "img_url": f"{BACKEND_HOST}/api/knowledge/image/{img_id}",
                "page_num": 1,
                "placeholder": placeholder,
                "para_idx": anchor_para_idx,
                "run_idx": -1,
                "is_inline": False,
                "position": "floating"  # 标记为浮动图片
            }
            all_img_info.append(img_info)
            placeholder_map[placeholder] = img_info

        except Exception as e:
            logger.warning(f"⚠️ 浮动图片[{draw_idx}]：处理失败：{e}", exc_info=True)
            continue

    # 5. 合并所有段落文本（带精准插入的占位符）
    final_text_parts = []
    for para_idx, para in enumerate(docx_doc.paragraphs):
        para_text = para.text.strip()
        if para_text:
            final_text_parts.append(para_text)
            logger.debug(f"📝 段落[{para_idx}]最终文本：{para_text[:100]}...")
    final_text = "\n\n".join(final_text_parts)
    
    logger.debug(f"📝 DOCX解析后最终文本长度：{len(final_text)}，占位符数量：{len(placeholder_map)}")
    
    # 6. 构造Document对象
    docx_document = Document(
        page_content=final_text,
        metadata={
            "page_num": 1,
            "filename": os.path.basename(docx_path),
            "placeholder_map": json.dumps(placeholder_map, ensure_ascii=False),
            "img_count": len(all_img_info),
            "inline_img_count": len([img for img in all_img_info if img["is_inline"]]),
            "floating_img_count": len([img for img in all_img_info if not img["is_inline"]])
        }
    )

    logger.info(f"✅ DOCX解析完成：{docx_path}，提取图片数：{len(all_img_info)}（inline:{len([img for img in all_img_info if img['is_inline']])}，floating:{len([img for img in all_img_info if not img['is_inline']])}）")
    return [docx_document], all_img_info

# ======================== 工具函数：文档格式化 ========================
def format_docs(docs):
    """格式化文档列表为字符串"""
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
            img_markdown = f"![文档图片（第{img_info['page_num']}页）]({img_info['img_url']})"
            text = text.replace(placeholder, img_markdown)
            replaced_count += 1
            logger.debug(f"🔄 替换占位符 {placeholder} → {img_info['img_url']}")
    
    logger.info(f"✅ 完成图片占位符替换，共替换 {replaced_count} 个占位符")
    return text

# ======================== 工具函数：媒体占位符替换（图片+视频） ========================
def replace_media_placeholders(text, placeholder_map):
    """
    替换文本中的图片占位符和视频索引
    :param text: 原始文本
    :param placeholder_map: 图片占位符映射
    :return: 替换后的文本
    """
    logger.debug(f"📥 待替换原始文本：{text[:200]}...")
    
    # 第一步：替换图片占位符
    text = replace_img_placeholders(text, placeholder_map)
    
    # 第二步：识别并替换视频索引为可播放的视频链接
    words = text.split()
    replaced_words = []
    video_replaced_count = 0
    for word in words:
        # 检查是否是视频文件（后缀在支持列表中）
        file_name, file_ext = os.path.splitext(word)
        if file_ext.lower() in SUPPORTED_VIDEO_EXTENSIONS:
            # 安全校验文件名
            safe_video_name = safe_filename(word)
            # 构造视频访问链接
            video_url = f"{BACKEND_HOST}/api/knowledge/video/{safe_video_name}"
            # 生成HTML5视频播放标签（支持前端直接播放）
            video_html = f'''
{video_url}
'''
            replaced_words.append(video_html)
            video_replaced_count += 1
            logger.debug(f"🔄 替换视频 {word} → {video_url}")
        else:
            replaced_words.append(word)
    
    # 重新拼接文本（保留原有格式）
    text = ' '.join(replaced_words)
    logger.info(f"✅ 完成媒体占位符替换：图片{len(placeholder_map)}个，视频{video_replaced_count}个")
    logger.debug(f"📤 替换后文本：{text[:200]}...")
    return text

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/knowledge.html')
def knowledge_page():
    return render_template('knowledge.html')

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
        # 安全校验：防止路径遍历攻击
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
        # 调试日志
        logger.info("\n===== 视频上传调试 =====")
        logger.info("请求文件：", request.files)
        logger.info("请求表单：", request.form)
        
        # 1. 获取上传文件
        file = request.files.get('video')
        if not file:
            logger.error("❌ 未接收到视频文件")
            return jsonify({
                'success': False,
                'message': '请选择要上传的视频文件'
            }), 400
        
        # 2. 文件名处理
        original_filename = file.filename
        filename = safe_filename(original_filename)
        logger.info(f"原始文件名：{original_filename} → 安全文件名：{filename}")
        
        # 3. 扩展名校验
        file_ext = os.path.splitext(filename)[1].lower()
        logger.info(f"提取扩展名：{file_ext}")
        if file_ext not in SUPPORTED_VIDEO_EXTENSIONS:
            logger.error(f"❌ 不支持的扩展名：{file_ext}")
            return jsonify({
                'success': False,
                'message': f'不支持的视频格式（{file_ext}），仅支持：{", ".join(SUPPORTED_VIDEO_EXTENSIONS)}'
            }), 415
        
        # 4. 重名处理
        video_save_path = os.path.join(VIDEO_DIR, filename)
        if os.path.exists(video_save_path):
            name, ext = os.path.splitext(filename)
            count = 1
            while os.path.exists(os.path.join(VIDEO_DIR, f"{name}_{count}{ext}")):
                count += 1
            filename = f"{name}_{count}{ext}"
            video_save_path = os.path.join(VIDEO_DIR, filename)
            logger.warning(f"⚠️ 重名，新文件名：{filename}")
        
        # 5. 保存文件
        file.save(video_save_path)
        logger.info(f"✅ 保存成功：{video_save_path}")
        
        # 6. 返回结果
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
                # 构造访问链接
                video_url = f"{BACKEND_HOST}/api/knowledge/video/{filename}"
                # 获取文件大小（转换为MB）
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
        
        # 删除视频文件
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
            logger.error("❌ 上传参数不完整：file={}, SM={}, file_type={}".format(
                bool(file), bool(SM), bool(file_type)
            ))
            return jsonify({
                'success': False,
                'message': '参数不完整（文件/名称/类型不能为空）'
            }), 400

        # 3. 路径处理
        entry = file.filename
        safe_entry = safe_filename(entry)  # 安全处理文件名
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
        logger.info(f"📤 保存文件：{file_path}，类型：{file_type}，扩展名：{file_ext}")

        # 6. 类型校验
        supported_types = {
            'text': ['.txt'],
            'pdf': ['.pdf'],
            'docx': ['.docx']
        }
        if file_type not in supported_types or file_ext not in supported_types[file_type]:
            os.remove(file_path)
            logger.error(f"❌ 文件类型不匹配：期望{file_type}({supported_types[file_type]})，实际{file_ext}")
            return jsonify({
                'success': False,
                'message': f'文件类型不匹配或不支持。请上传类型为 {file_type} 的文件（如: {", ".join(supported_types[file_type])}）。'
            }), 415

        # 7. 加载文档+提取图片
        docs = []
        img_info_list = []
        if file_type == 'text':
            # 文本文件加载
            encodings = ['utf-8', 'gbk', 'gb2312', 'big5', 'ANSI']
            for encoding in encodings:
                try:
                    loader = TextLoader(file_path, encoding=encoding)
                    docs = loader.load()
                    logger.info(f"✅ 文本文件加载成功，编码：{encoding}")
                    break
                except Exception as e:
                    if encoding == encodings[-1]:
                        os.remove(file_path)
                        logger.error(f"❌ 文本文件加载失败：{e}", exc_info=True)
                        return jsonify({
                            'success': False,
                            'message': f'无法加载文件，编码错误: {str(e)}'
                        }), 500
        elif file_type == 'pdf':
            # PDF文件：精准解析（带图片位置）
            docs, img_info_list = parse_pdf_with_fixed_image_position(file_path)
        elif file_type == 'docx':
            # DOCX文件解析（重构版，对齐PDF逻辑）
            try:
                docs, img_info_list = parse_docx_with_images(file_path)
            except Exception as e:
                os.remove(file_path)
                logger.error(f"❌ 解析DOCX失败: {e}", exc_info=True)
                return jsonify({
                    'success': False,
                    'message': f'无法解析DOCX图片: {str(e)}'
                }), 500

        # 8. 空文档校验
        if not docs or all(not doc.page_content.strip() for doc in docs):
            os.remove(file_path)
            for img_info in img_info_list:
                img_path = os.path.join(IMAGES_DIR, img_info["img_id"])
                if os.path.exists(img_path):
                    os.remove(img_path)
            logger.error(f"❌ 文件内容为空：{file_path}")
            return jsonify({
                'success': False,
                'message': f'文件 "{entry}" 内容为空。'
            }), 400

        # 9. 记录文件元信息
        file_info = {
            'original_filename': safe_entry,
            'type': file_type,
            'SM': SM,
            'path': file_path,
            'images': img_info_list,
            'img_count': len(img_info_list)
        }

        # 10. 文本分块（优化：避免拆分占位符，关键修复：继承placeholder_map）
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=50,  # 减小重叠，避免重复占位符
            length_function=len,
            separators=["\n\n", "\n", "[IMG_", "]", " ", ""]  # 优先按占位符分割
        )
        splits = text_splitter.split_documents(docs)
        logger.info(f"📝 文档分块完成：原文档数{len(docs)} → 分块数{len(splits)}")

        # 关键修复：给每个分块继承原始的placeholder_map
        # 从原始文档中提取placeholder_map（优先取第一个文档）
        original_placeholder_map = {}
        if docs and 'placeholder_map' in docs[0].metadata:
            try:
                original_placeholder_map = json.loads(docs[0].metadata['placeholder_map'])
                logger.debug(f"📌 原始placeholder_map：{original_placeholder_map}")
            except:
                original_placeholder_map = {}
        
        # 为每个分块设置metadata（确保placeholder_map存在）
        for idx, split in enumerate(splits):
            split.metadata["filename"] = safe_entry
            split.metadata["file_type"] = file_type
            # 强制写入placeholder_map（JSON字符串）
            split.metadata["placeholder_map"] = json.dumps(original_placeholder_map, ensure_ascii=False)
            split.metadata["chunk_idx"] = idx
            logger.debug(f"🔖 分块[{idx}]metadata：placeholder_map={split.metadata['placeholder_map'][:100]}...")

        # 11. 向量入库
        vectorstore.add_documents(splits)
        logger.info(f"✅ 向量入库完成：{len(splits)} 个分块")

        # 12. 更新元信息文件
        if os.path.exists(LINKS_FILE):
            with open(LINKS_FILE, 'r', encoding='utf-8') as f:
                existing = json.load(f)
        else:
            existing = []
        existing.append(file_info)
        with open(LINKS_FILE, 'w', encoding='utf-8') as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)

        logger.info(f"✅ 文件 [{safe_entry}] 处理完成（提取{len(img_info_list)}张图片）")
        return jsonify({
            'success': True,
            'message': f'文件 "{entry}" 上传成功，提取到 {len(img_info_list)} 张图片。',
            'img_count': len(img_info_list)
        }), 200

    except Exception as e:
        logger.error(f"❌ 文件上传出错：{e}", exc_info=True)
        return jsonify({
            'success': False,
            'message': f'服务器内部错误：{str(e)}'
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
    """联动删除：文件+元信息+向量数据+图片（增加容错）"""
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

    # 删除关联图片（增加存在性校验和异常捕获）
    img_info_list = target_entry.get("images", [])
    for img_info in img_info_list:
        img_path = os.path.join(images_dir, img_info["img_id"])
        if os.path.exists(img_path):
            try:
                os.remove(img_path)
                logger.info(f"✅ 已删除图片 [{img_info['img_id']}]")
            except Exception as e:
                logger.warning(f"⚠️ 图片删除失败 {img_path}：{e}")
        else:
            logger.warning(f"⚠️ 图片不存在 {img_path}，跳过")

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

# ======================== RAG查询核心函数（修复占位符解析） ========================
def query_rag(message):
    """RAG查询（图片+视频位置固定）"""
    try:
        logger.info(f"\n===== RAG查询开始 =====")
        logger.info(f"📩 查询内容：{message}")
        
        # 检索相似文档
        docs_with_score = vectorstore.similarity_search_with_score(message, k=1)
        if not docs_with_score:
            logger.warning("❌ 未检索到相似文档")
            return f"{message}你是精英AI企业AI助手，你可以回答用户的问题，但是你没有找到相关的知识，你会向用户提供一些建议。"

        doc, score = docs_with_score[0]
        similarity = 1 - score
        logger.info(f"📊 检索到相似文档：相似度={similarity:.4f}，文件名={doc.metadata.get('filename')}，分块索引={doc.metadata.get('chunk_idx')}")

        if similarity < 0.05:
            logger.warning(f"❌ 相似度过低（{similarity:.4f} < 0.05），返回默认提示")
            return f"{message}你是精英AI企业AI助手，你可以回答用户的问题，但是你没有找到相关的知识，你会向用户提供一些建议。"
        else:
            # 解析占位符映射并替换（图片+视频）
            # 优先读placeholder_map，其次读images，确保最终是字典
            placeholder_str = doc.metadata.get("placeholder_map", doc.metadata.get("images", "{}"))
            # logger.debug(f"📌 原始placeholder_str：{placeholder_str[:200]}...")
            
            # 容错解析placeholder_map
            placeholder_map = {}
            try:
                placeholder_map = json.loads(placeholder_str)
                # 强制转为字典（避免列表）
                if not isinstance(placeholder_map, dict):
                    placeholder_map = {}
                    logger.warning("⚠️ placeholder_map不是字典，重置为空")
            except Exception as e:
                logger.warning(f"⚠️ 解析placeholder_map失败：{e}，重置为空")
                placeholder_map = {}
            
            # logger.debug(f"📌 解析后的placeholder_map：{placeholder_map}")
            # logger.debug(f"📝 原始文档内容：{doc.page_content[:200]}...")
            
            # 替换图片占位符和视频索引
            result = replace_media_placeholders(doc.page_content, placeholder_map)
            
            logger.info("✅ RAG查询完成，返回内容含图片+视频链接")
            logger.debug(f"📤 最终返回内容：{result[:200]}...")
            return result
    except Exception as e:
        logger.error(f"❌ RAG查询失败：{e}", exc_info=True)
        return f"处理失败：{str(e)}"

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
            files.append({
                'id': idx,
                'name': link.get('original_filename', ''),
                'type': link.get('type', ''),
                'SM': link.get('SM', ''),
                'image_count': len(link.get('images', [])),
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

# ======================== 新增：HTTP调用query_rag的接口 ========================
@app.route('/api/rag/query', methods=['POST'])
def rag_http_query():
    """
    前端通过HTTP请求调用query_rag的接口
    请求体：{"message": "用户问题"}
    响应体：{"success": bool, "data": {"answer": "RAG召回结果"}, "message": "提示信息"}
    """
    try:
        # 解析前端传递的JSON数据
        req_data = request.get_json()
        user_message = req_data.get("message", "").strip()
        
        if not user_message:
            return jsonify({
                "success": False,
                "message": "请输入有效的查询内容"
            })
        
        # 调用query_rag获取RAG召回结果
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

# ======================== 主函数 ========================
if __name__ == '__main__':
    """启动服务"""
    init_chramo()
    # 注释测试查询，避免启动阻塞
    # test_result = query_rag("申请appid")
    # print(f"测试查询结果：{test_result}")
    # 启动SocketIO服务
    socketio.run(app, host='0.0.0.0', port=5174, debug=True)