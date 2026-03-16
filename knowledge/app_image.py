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

# ======================== 应用初始化 ========================
app = Flask(__name__)
# 配置跨域：允许前端5173端口访问
CORS(app, origins="http://localhost:5173")
# 初始化SocketIO（支持实时通信）
socketio = SocketIO(app, cors_allowed_origins="http://localhost:5173")

# ======================== 目录配置（核心路径） ========================
KNOWLEDGE_BASE_DIR = "./knowledge_base"
DOCUMENTS_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "documents")
IMAGES_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "images")
LINKS_FILE = os.path.join(KNOWLEDGE_BASE_DIR, "links.json")
chroma_persist_dir = "./chroma_db"
wenjian_dir = "./wenjian"

# ======================== 目录初始化 ========================
os.makedirs(DOCUMENTS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)
if not os.path.exists(LINKS_FILE):
    with open(LINKS_FILE, 'w', encoding='utf-8') as f:
        json.dump([], f, ensure_ascii=False)

# ======================== 全局变量声明 ========================
global vectorstore, retriever, rag_chain

# ======================== 向量库初始化函数 ========================
def init_chramo():
    """初始化Chroma向量库（BGE-M3模型）"""
    global vectorstore, retriever, rag_chain
    os.makedirs(chroma_persist_dir, exist_ok=True)
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=r"C:\Users\admin\Desktop\BAAI\bge-m3",
            model_kwargs={'device': 'cuda'},  # 无GPU改为'cpu'
            encode_kwargs={'normalize_embeddings': True}
        )
        vectorstore = Chroma(
            persist_directory=chroma_persist_dir,
            embedding_function=embeddings
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
        print("✅ 向量库初始化成功")
    except Exception as e:
        print(f"❌ 向量库初始化失败：{e}")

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

            # 5. 保存图片到本地
            img_id = f"{uuid.uuid4()}.{img_ext}"
            img_save_path = os.path.join(IMAGES_DIR, img_id)
            with open(img_save_path, "wb") as f:
                f.write(img_bytes)
            
            # 6. 构建图片信息
            backend_host = "http://127.0.0.1:5174"  # 后端服务地址
            img_url = f"{backend_host}/api/knowledge/image/{img_id}"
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
                "placeholder_map": json.dumps(placeholder_map)
            }
        )
        page_docs.append(page_doc)

    doc.close()
    return page_docs, all_img_info

# ======================== 工具函数：文档格式化 ========================
def format_docs(docs):
    """格式化文档列表为字符串"""
    return "\n\n".join(doc.page_content for doc in docs)


@app.route('/')
def knowledge_page():
    return render_template('knowledge.html')



# ======================== 工具函数：占位符替换为图片标签 ========================
def replace_img_placeholders(text, placeholder_map):
    """按占位符映射替换为图片标签（保持原始位置）"""
    for placeholder, img_info in placeholder_map.items():
        img_markdown = f"![文档图片（第{img_info['page_num']}页）]({img_info['img_url']})"
        text = text.replace(placeholder, img_markdown)
    return text

# ======================== SocketIO实时通信事件 ========================
@socketio.on('connect')
def handle_connect():
    print('✅ 客户端已连接')

@socketio.on('message')
def handle_message(data):
    """处理客户端消息，返回RAG结果"""
    message = data.get('message', '')
    userId2 = data.get('userId', '')
    print(f'📩 接收到用户 [{userId2}] 的消息: {message}')
    
    processed_message = query_rag(message)
    
    socketio.emit('response', {
        'message': processed_message,
        'userId': userId2
    })
    print(f'📤 发送给用户 [{userId2}] 的消息: {processed_message}')

@socketio.on('disconnect')
def handle_disconnect():
    print('❌ 客户端已断开连接')

# ======================== 图片访问接口 ========================
@app.route('/api/knowledge/image/<path:img_id>', methods=['GET'])
def get_knowledge_image(img_id):
    """返回提取的图片文件"""
    try:
        return send_from_directory(IMAGES_DIR, img_id)
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'图片加载失败: {str(e)}'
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
            return jsonify({
                'success': False,
                'message': '参数不完整（文件/名称/类型不能为空）'
            }), 400

        # 3. 路径处理
        entry = file.filename
        file_path = os.path.join(DOCUMENTS_DIR, entry)

        # 4. 重名检测
        if os.path.exists(file_path):
            return jsonify({
                'success': False,
                'message': f'文件 "{entry}" 已存在，无法重复上传。'
            }), 409

        # 5. 保存文件
        file.save(file_path)
        file_ext = os.path.splitext(entry)[1].lower()

        # 6. 类型校验
        supported_types = {
            'text': ['.txt'],
            'pdf': ['.pdf'],
            'docx': ['.docx']
        }
        if file_type not in supported_types or file_ext not in supported_types[file_type]:
            os.remove(file_path)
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
                    break
                except Exception as e:
                    if encoding == encodings[-1]:
                        os.remove(file_path)
                        return jsonify({
                            'success': False,
                            'message': f'无法加载文件，编码错误: {str(e)}'
                        }), 500
        elif file_type == 'pdf':
            # PDF文件：精准解析（带图片位置）
            docs, img_info_list = parse_pdf_with_fixed_image_position(file_path)
        elif file_type == 'docx':
            # Word文件加载
            try:
                loader = Docx2txtLoader(file_path)
                docs = loader.load()
            except Exception as e:
                if 'File is not a zip file' in str(e):
                    os.remove(file_path)
                    return jsonify({
                        'success': False,
                        'message': f'文件 "{entry}" 不是有效的 .docx 文件。'
                    }), 400
                os.remove(file_path)
                return jsonify({
                    'success': False,
                    'message': f'无法加载 .docx 文件: {str(e)}'
                }), 500

        # 8. 空文档校验
        if not docs or all(not doc.page_content.strip() for doc in docs):
            os.remove(file_path)
            for img_info in img_info_list:
                img_path = os.path.join(IMAGES_DIR, img_info["img_id"])
                if os.path.exists(img_path):
                    os.remove(img_path)
            return jsonify({
                'success': False,
                'message': f'文件 "{entry}" 内容为空。'
            }), 400

        # 9. 记录文件元信息
        file_info = {
            'original_filename': entry,
            'type': file_type,
            'SM': SM,
            'path': file_path,
            'images': img_info_list
        }

        # 10. 文本分块
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        splits = text_splitter.split_documents(docs)

        # 11. 处理分块元数据
        for doc in splits:
            doc.metadata["filename"] = entry
            # 保留占位符映射（转JSON字符串）
            if 'placeholder_map' in doc.metadata:
                doc.metadata['images'] = doc.metadata['placeholder_map']
            else:
                doc.metadata['images'] = json.dumps([])

        # 12. 向量入库
        vectorstore.add_documents(splits)

        # 13. 更新元信息文件
        if os.path.exists(LINKS_FILE):
            with open(LINKS_FILE, 'r', encoding='utf-8') as f:
                existing = json.load(f)
        else:
            existing = []
        existing.append(file_info)
        with open(LINKS_FILE, 'w', encoding='utf-8') as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)

        print(f"✅ 文件 [{entry}] 处理完成（提取{len(img_info_list)}张图片）")
        return jsonify({
            'success': True,
            'message': f'文件 "{entry}" 上传成功，提取到 {len(img_info_list)} 张图片。'
        }), 200

    except Exception as e:
        print(f"❌ 文件上传出错：{e}")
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
        return jsonify({"success": False, "message": f"删除出错: {str(e)}"}), 500

# ======================== 核心删除函数 ========================
def delete_resource_by_name(target_name):
    """联动删除：文件+元信息+向量数据+图片"""
    links_file = "./knowledge_base/links.json"
    documents_dir = "./knowledge_base/documents"
    images_dir = "./knowledge_base/images"

    if not os.path.exists(links_file):
        print(f"❌ 元信息文件不存在")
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
        print(f"❌ 未找到文件 [{target_name}]")
        return False

    # 删除关联图片
    img_info_list = target_entry.get("images", [])
    for img_info in img_info_list:
        img_path = os.path.join(images_dir, img_info["img_id"])
        if os.path.exists(img_path):
            os.remove(img_path)
            print(f"✅ 已删除图片 [{img_info['img_id']}]")

    # 删除文档文件
    file_path = os.path.join(documents_dir, target_name)
    if os.path.exists(file_path):
        os.remove(file_path)
        print(f"✅ 已删除文档 [{target_name}]")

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
            print(f"✅ 已删除 {len(ids_to_delete)} 条向量数据")
    except Exception as e:
        print(f"❌ 删除向量数据失败：{e}")
        return False

    return True

# ======================== RAG查询核心函数 ========================
def query_rag(message):
    """RAG查询（图片位置固定）"""
    try:
        # 检索相似文档
        docs_with_score = vectorstore.similarity_search_with_score(message, k=1)
        if not docs_with_score:
            return f"{message}你是精英AI企业AI助手，你可以回答用户的问题，但是你没有找到相关的知识，你会向用户提供一些建议。"

        doc, score = docs_with_score[0]
        similarity = 1 - score
        print(f"📊 检索到相似文档，相似度：{similarity:.4f}")

        if similarity < 0.05:
            return f"{message}你是精英AI企业AI助手，你可以回答用户的问题，但是你没有找到相关的知识，你会向用户提供一些建议。"
        else:
            # 解析占位符映射并替换
            placeholder_map = json.loads(doc.metadata.get("placeholder_map", doc.metadata.get("images", "{}")))
            # 兼容空映射
            if not isinstance(placeholder_map, dict):
                placeholder_map = {}
            result = replace_img_placeholders(doc.page_content, placeholder_map)
            print("✅ RAG查询完成，返回内容含图片位置固定")
            return result
    except Exception as e:
        print(f"❌ RAG查询失败：{e}")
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
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'message': str(e)}), 500

# ======================== 文件下载接口 ========================
@app.route('/api/knowledge/download/<path:filename>', methods=['GET'])
def downloadResource(filename):
    """文件下载接口"""
    try:
        return send_from_directory(DOCUMENTS_DIR, filename, as_attachment=True)
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'下载失败: {str(e)}'
        }), 500

# ======================== 主函数 ========================
if __name__ == '__main__':
    """启动服务"""
    init_chramo()
    # 测试查询（可选）
    test_result = query_rag("申请APPID")
    print(f"测试查询结果：{test_result}")
    # 启动SocketIO服务
    socketio.run(app, host='0.0.0.0', port=5174, debug=True)