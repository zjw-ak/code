# 顶部新增MySQL依赖
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

from flask import Flask, request, jsonify, render_template, send_from_directory
import json
import os
import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.prompts import PromptTemplate

from werkzeug.utils import secure_filename
from langchain_community.document_loaders import TextLoader, PyPDFLoader , Docx2txtLoader
import shutil
from flask_cors import CORS
import socket
import threading
# 新增知识图谱核心依赖
import networkx as nx
import numpy as np
import pickle
from typing import Dict, List, Tuple

# 初始化Flask应用
app = Flask(__name__)
CORS(app)  # 全局跨域
from flask_socketio import SocketIO

socketio = SocketIO(app, cors_allowed_origins="http://localhost:5173")

# -------------------------- 知识图谱配置（新增） --------------------------
# 图谱持久化路径（替代原Chroma向量库路径）
KG_PERSIST_DIR = "./knowledge_graph"
KG_FILE = os.path.join(KG_PERSIST_DIR, "graph_data.pkl")
# 节点属性常量
NODE_ATTR_TEXT = "text"
NODE_ATTR_CONCEPTS = "concepts"
NODE_ATTR_EMBEDDING = "embedding"
NODE_ATTR_FILENAME = "filename"
# 边权重阈值
EDGE_WEIGHT_THRESHOLD = 0.6

# -------------------------- 原有配置（保留） --------------------------
KNOWLEDGE_BASE_DIR =  "./knowledge_base"
DOCUMENTS_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "documents")
LINKS_FILE = os.path.join(KNOWLEDGE_BASE_DIR, "links.json")

wenjian_dir = "./wenjian"

# 初始化目录
os.makedirs(DOCUMENTS_DIR, exist_ok=True)
os.makedirs(KG_PERSIST_DIR, exist_ok=True)
if not os.path.exists(LINKS_FILE):
    with open(LINKS_FILE, 'w', encoding='utf-8') as f:
        json.dump([], f, ensure_ascii=False)

# -------------------------- 全局变量（替换原Chroma相关） --------------------------
global graph, embeddings_model
graph = nx.Graph()  # 核心知识图谱对象
embeddings_model = None  # 嵌入模型

# -------------------------- SocketIO通信（保留，仅修改检索逻辑） --------------------------
@socketio.on('connect')
def handle_connect():
    print('客户端已连接')

@socketio.on('message')
def handle_message(data):
    """
    处理接收到的消息并打印，然后返回处理后的内容
    """
    message = data.get('message')
    userId2 = data.get('userId')
    print(f'接收到用户 {userId2} 的消息: {message}')
    # 替换为知识图谱检索
    processed_message = query_kg_rag(message)
    # 发送处理后的内容
    socketio.emit('response', {
            'message': processed_message,
            'userId': userId2
        })

@socketio.on('disconnect')
def handle_disconnect():
    print('客户端已断开连接')

# -------------------------- 知识图谱核心函数（新增） --------------------------
def init_kg():
    """
    初始化知识图谱（替代原init_chramo）
    1. 加载嵌入模型
    2. 加载持久化的图谱（若存在）
    """
    global graph, embeddings_model
    try:
        # 1. 初始化嵌入模型（复用原有bge-m3配置）
        embeddings_model = HuggingFaceEmbeddings(
            model_name=r"C:\Users\admin\Desktop\BAAI\bge-m3",
            model_kwargs={'device': 'cuda'},
            encode_kwargs={'normalize_embeddings': True}
        )
        # 2. 加载已有图谱（若存在）
        if os.path.exists(KG_FILE):
            with open(KG_FILE, 'rb') as f:
                graph = pickle.load(f)
            print(f"✅ 已加载现有知识图谱：{graph.number_of_nodes()} 节点, {graph.number_of_edges()} 边")
        else:
            graph = nx.Graph()
            print("✅ 初始化新的知识图谱")
    except Exception as e:
        print(f"❌ 知识图谱初始化失败：{e}")
        raise e

def save_kg():
    """持久化知识图谱到本地"""
    with open(KG_FILE, 'wb') as f:
        pickle.dump(graph, f)
    print(f"✅ 知识图谱已保存：{graph.number_of_nodes()} 节点, {graph.number_of_edges()} 边")

def extract_concepts(text: str) -> List[str]:
    """
    从文本块提取核心概念（极简版，可替换为LLM提取）
    注：若需更精准，可替换为GPT/本地LLM提取概念
    """
    # 极简版：按标点分割取名词性片段（可替换为LLM）
    import re
    # 提取中文名词/短语（简单规则）
    pattern = re.compile(r'[\u4e00-\u9fa5]{2,6}')
    concepts = list(set(pattern.findall(text)))[:5]  # 最多5个核心概念
    return concepts if concepts else ["未知概念"]

def add_chunks_to_kg(chunks: List, filename: str):
    """
    将文本块添加到知识图谱
    :param chunks: langchain分割后的文档块列表
    :param filename: 所属文件名（用于节点过滤）
    """
    global graph
    # 1. 为新块生成ID（避免重复）
    next_node_id = max(graph.nodes) + 1 if graph.nodes else 0
    new_node_ids = []
    
    # 2. 提取文本和生成嵌入
    chunk_texts = [doc.page_content for doc in chunks]
    chunk_embeddings = embeddings_model.embed_documents(chunk_texts)
    
    # 3. 添加新节点
    for i, (chunk, emb) in enumerate(zip(chunks, chunk_embeddings)):
        node_id = next_node_id + i
        concepts = extract_concepts(chunk.page_content)
        graph.add_node(
            node_id,
            **{
                NODE_ATTR_TEXT: chunk.page_content,
                NODE_ATTR_CONCEPTS: concepts,
                NODE_ATTR_EMBEDDING: emb,
                NODE_ATTR_FILENAME: filename
            }
        )
        new_node_ids.append(node_id)
    
    # 4. 为新节点创建边（与所有节点计算关联）
    # 4.1 所有节点对（新节点 vs 所有节点）
    all_node_ids = list(graph.nodes)
    for i in new_node_ids:
        for j in all_node_ids:
            if i == j:
                continue
            # 计算共享概念
            concepts_i = set(graph.nodes[i][NODE_ATTR_CONCEPTS])
            concepts_j = set(graph.nodes[j][NODE_ATTR_CONCEPTS])
            shared_concepts = concepts_i & concepts_j
            if not shared_concepts:
                continue
            
            # 计算嵌入相似度
            emb_i = graph.nodes[i][NODE_ATTR_EMBEDDING]
            emb_j = graph.nodes[j][NODE_ATTR_EMBEDDING]
            sim = np.dot(emb_i, emb_j) / (np.linalg.norm(emb_i) * np.linalg.norm(emb_j))
            
            # 计算综合权重（70%相似度 + 30%共享概念占比）
            share_ratio = len(shared_concepts) / min(len(concepts_i), len(concepts_j))
            weight = 0.7 * sim + 0.3 * share_ratio
            
            # 权重达标则添加边
            if weight > EDGE_WEIGHT_THRESHOLD:
                graph.add_edge(
                    i, j,
                    weight=weight,
                    similarity=sim,
                    shared_concepts=list(shared_concepts)
                )
    
    # 5. 保存图谱
    save_kg()

def remove_file_from_kg(filename: str):
    """
    从知识图谱中删除指定文件的所有节点和关联边
    :param filename: 要删除的文件名
    """
    global graph
    # 1. 找到所有属于该文件的节点
    nodes_to_delete = [
        node_id for node_id, attrs in graph.nodes(data=True)
        if attrs.get(NODE_ATTR_FILENAME) == filename
    ]
    if not nodes_to_delete:
        print(f"⚠️ 图谱中未找到 {filename} 相关节点")
        return
    
    # 2. 删除节点（自动删除关联边）
    graph.remove_nodes_from(nodes_to_delete)
    print(f"✅ 从图谱中删除 {len(nodes_to_delete)} 个节点")
    
    # 3. 保存更新后的图谱
    save_kg()

def traverse_kg(query: str, top_k: int = 2) -> Tuple[List[str], float]:
    """
    遍历知识图谱检索相关文本
    :param query: 用户查询
    :param top_k: 核心节点数
    :return: (相关文本列表, 最高相似度)
    """
    global graph
    if graph.number_of_nodes() == 0:
        return [], 0.0
    
    # 1. 生成查询嵌入
    query_emb = embeddings_model.embed_query(query)
    
    # 2. 计算查询与所有节点的相似度
    node_sims = []
    for node_id, attrs in graph.nodes(data=True):
        node_emb = attrs[NODE_ATTR_EMBEDDING]
        sim = np.dot(query_emb, node_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(node_emb))
        node_sims.append((node_id, sim))
    
    # 3. 按相似度排序取top_k核心节点
    node_sims.sort(key=lambda x: x[1], reverse=True)
    top_nodes = [n[0] for n in node_sims[:top_k]]
    max_sim = node_sims[0][1] if node_sims else 0.0
    
    # 4. 遍历核心节点的邻居（间接相关节点）
    related_node_ids = set(top_nodes)
    for node in top_nodes:
        # 取权重>阈值的邻居
        neighbors = [
            n for n in graph.neighbors(node)
            if graph[node][n]["weight"] > EDGE_WEIGHT_THRESHOLD
        ]
        related_node_ids.update(neighbors)
    
    # 5. 提取相关文本
    related_texts = [
        graph.nodes[node_id][NODE_ATTR_TEXT]
        for node_id in related_node_ids
    ]
    
    return related_texts, max_sim

# -------------------------- 原有接口（修改核心逻辑） --------------------------
@app.route('/')
def knowledge_page():
    return render_template('knowledge.html')

# 文件上传接口（修改：替换Chroma为知识图谱）
@app.route('/api/knowledge/upload/file', methods=['POST'])
def upload_file():
    try:
        # 1. 获取参数（保留）
        file = request.files.get('file')
        SM = request.form.get('name')
        file_type = request.form.get('type')

        if not file or not SM or not file_type:
            return jsonify({
                'success': False,
                'message': '参数不完整'
            }), 400

        # 2. 准备文件路径（保留）
        entry = file.filename
        file_path = os.path.join(DOCUMENTS_DIR, entry)

        if os.path.exists(file_path):
            return jsonify({
                'success': False,
                'message': f'文件 "{entry}" 已存在，无法重复上传。'
            }), 409

        # 3. 保存文件（保留）
        file.save(file_path)
        file_ext = os.path.splitext(entry)[1].lower()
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

        # 4. 加载文件（保留）
        if file_type == 'text':
            encodings = ['utf-8', 'gbk', 'gb2312', 'big5', 'ANSI']
            for encoding in encodings:
                try:
                    print(f"尝试使用 {encoding} 编码加载文件")
                    loader = TextLoader(file_path, encoding=encoding)
                    docs = loader.load()
                    break
                except Exception as e:
                    print(f"使用 {encoding} 编码加载文件失败: {str(e)}")
                    if encoding == encodings[-1]:
                        os.remove(file_path)
                        return jsonify({
                            'success': False,
                            'message': f'无法加载文件，可能是编码问题，错误信息: {str(e)}'
                        }), 500
        elif file_type == 'pdf':
            loader = PyPDFLoader(file_path)
            docs = loader.load()
        elif file_type == 'docx':
            try:
                loader = Docx2txtLoader(file_path)
                docs = loader.load()
            except Exception as e:
                if 'File is not a zip file' in str(e):
                    os.remove(file_path)
                    return jsonify({
                        'success': False,
                        'message': f'文件 "{entry}" 不是有效的 .docx 文件，可能内容为空，请检查文件。'
                    }), 400
                os.remove(file_path)
                return jsonify({
                    'success': False,
                    'message': f'无法加载 .docx 文件，可能文件格式有误，错误信息: {str(e)}'
                }), 500
        else:
            os.remove(file_path)
            return jsonify({
                'success': False,
                'message': '不支持的文件类型'
            }), 415

        # 检查空内容（保留）
        if not docs or all(not doc.page_content.strip() for doc in docs):
            os.remove(file_path)
            return jsonify({
                'success': False,
                'message': f'文件 "{entry}" 内容为空，请上传有实际内容的文件。'
            }), 400
    
        # 5. 文档分块（保留）
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        splits = text_splitter.split_documents(docs)
        for doc in splits:
            doc.metadata["filename"] = entry

        # 6. 替换：添加到知识图谱（替代原vectorstore.add_documents）
        add_chunks_to_kg(splits, entry)

        # 7. 更新links.json（保留）
        if os.path.exists(LINKS_FILE):
            with open(LINKS_FILE, 'r', encoding='utf-8') as f:
                existing = json.load(f)
        else:
            existing = []
        existing.append({
            'original_filename': entry,
            'type': file_type,
            'SM': SM,
            'path': file_path
        })
        with open(LINKS_FILE, 'w', encoding='utf-8') as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)

        print(f"✅ 文件 {entry} 处理完成（知识图谱新增 {len(splits)} 个节点）")

        return jsonify({
            'success': True,
            'message': f'文件 "{entry}" 上传成功。'
        }), 200

    except Exception as e:
        print(f"❌ 上传过程出错：{e}")
        return jsonify({
            'success': False,
            'message': f'服务器内部错误：{str(e)}'
        }), 500

# 删除接口（修改：添加图谱删除逻辑）
@app.route('/api/knowledge/delete/<path:filename>', methods=['DELETE'])
def delete_resource(filename):
    try:
        success = delete_resource_by_name(filename)
        if success:
            return jsonify({"success": True, "message": "删除成功"})
        else:
            return jsonify({"success": False, "message": "删除失败"}), 404
    except Exception as e:
        return jsonify({"success": False, "message": f"删除出错: {str(e)}"}), 500

def delete_resource_by_name(target_name):
    """修改：添加知识图谱删除逻辑"""
    # 步骤1：删除文件（保留原有逻辑）
    links_file = "./knowledge_base/links.json"
    documents_dir = "./knowledge_base/documents"
    if not os.path.exists(links_file):
        print(f"❌ {links_file} 不存在，无法删除")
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
        print(f"❌ links.json 中未找到 name 为 {target_name} 的记录")
        return False

    # 删除物理文件
    filename = target_name
    file_path = os.path.join(documents_dir, filename)
    if os.path.exists(file_path):
        os.remove(file_path)
        print(f"✅ 已删除 documents 中的文件：{filename}")

    # 删除links.json记录
    links.pop(target_idx)
    with open(links_file, "w", encoding="utf-8") as f:
        json.dump(links, f, ensure_ascii=False, indent=2)
    print(f"✅ 已从 links.json 中删除 name 为 {target_name} 的记录")

    # 步骤2：新增：删除知识图谱中对应节点
    remove_file_from_kg(filename)

    return True

# 检索函数（替换原query_rag）
def query_kg_rag(message):
    """知识图谱版检索函数"""
    try:
        # 遍历知识图谱
        related_texts, max_sim = traverse_kg(message, top_k=2)
        
        if not related_texts or max_sim < 0.05:
            result = f"{message}\n你是精英AI企业AI助手，你可以回答用户的问题，但是你没有找到相关的知识，你会向用户提供一些建议。"
            return result
        else:
            # 拼接相关文本
            result = "\n\n".join(related_texts)
            print(f"📝 检索结果（相似度：{max_sim:.4f}）：{result[:200]}...")
            return result
    except Exception as e:
        print(f"❌ 检索失败：{e}")
        return f"{message}\n检索出错：{str(e)}"

# 知识库列表接口（保留）
@app.route('/api/knowledge/list', methods=['GET'])
def get_knowledge_list():
    try:
        links_file = "./knowledge_base/links.json"
        if not os.path.exists(links_file):
            return jsonify({
                'success': True,
                'data': []
            })

        with open(links_file, "r", encoding="utf-8") as f:
            links = json.load(f)

        files = []
        for idx, link in enumerate(links, start=1):
            files.append({
                'id': idx,
                'name': link.get('original_filename', ''),
                'type': link.get('type', ''),
                'SM': link.get('SM', ''),
                'operations': ['download', 'delete']
            })

        return jsonify({
            'success': True,
            'data': files
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

# 下载接口（保留）
@app.route('/api/knowledge/download/<path:filename>', methods=['GET'])
def downloadResource(filename):
    try:
        return send_from_directory(DOCUMENTS_DIR, filename, as_attachment=True)
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'下载失败: {str(e)}'
        }), 500

# -------------------------- 主函数（修改初始化） --------------------------
if __name__ == '__main__':
    # 初始化知识图谱（替代原init_chramo）
    init_kg()
    # 启动服务
    processed_message = query_kg_rag("你好,你知道精英AI的微子科技吗？")
    print("测试知识图谱效果————————————————————————————————————————"+processed_message)
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)