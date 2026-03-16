# 顶部新增MySQL依赖
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

from flask import Flask, request, jsonify, render_template, send_from_directory  # 补充导入 send_from_directory
# 在文件顶部新增
import json
import os
import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma  # 新版导入
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.prompts import PromptTemplate

from werkzeug.utils import secure_filename
from langchain_community.document_loaders import TextLoader, PyPDFLoader , Docx2txtLoader # 新增
import shutil
from flask_cors import CORS
# 新增 socket 和 threading 模块导入
import socket
import threading
# 初始化Flask应用
app = Flask(__name__)
from flask_socketio import SocketIO

socketio = SocketIO(app, cors_allowed_origins="http://localhost:5173")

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
    # 添加消息处理逻辑，这里将消息转为大写
    processed_message = query_rag(message)
    # 发送处理后的内容
    socketio.emit('response', {
            'message': processed_message,
            'userId': userId2
        })
    #print('发送消息:', processed_message)

@socketio.on('disconnect')
def handle_disconnect():
    print('客户端已断开连接')


#知识库配置,路径
KNOWLEDGE_BASE_DIR =  "./knowledge_base"
DOCUMENTS_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "documents")
LINKS_FILE = os.path.join(KNOWLEDGE_BASE_DIR, "links.json")

chroma_persist_dir = "./chroma_db"
wenjian_dir = "./wenjian"

#初始化知识库
os.makedirs(DOCUMENTS_DIR, exist_ok=True)
if not os.path.exists(LINKS_FILE):
    with open(LINKS_FILE, 'w', encoding='utf-8') as f:
        json.dump([], f, ensure_ascii=False)


def init_chramo():
    global vectorstore, retriever, rag_chain
    chroma_persist_dir = "./chroma_db"
    os.makedirs(chroma_persist_dir, exist_ok=True)
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=r"C:\Users\admin\Desktop\BAAI\bge-m3",
            model_kwargs={'device': 'cuda'},
            encode_kwargs={'normalize_embeddings': True}
        )
        vectorstore = Chroma(
            persist_directory=chroma_persist_dir,
            embedding_function=embeddings
        )

        #设立检索器
        retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    except Exception as e:
        print(f"❌ 向量库初始化失败：{e}")

# 原有：文档格式化函数（保留不修改）
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

@app.route('/')
def knowledge_page():
    return render_template('knowledge.html')




# 文件上传接口
@app.route('/api/knowledge/upload/file', methods=['POST'])
def upload_file():
    try:
        # 1. 获取参数 (参数传递逻辑本身是正确的)
        file = request.files.get('file')
        SM = request.form.get('name')
        file_type = request.form.get('type')

        # 2. 基础校验 (参数传递的校验逻辑是正确的)
        if not file or not SM or not file_type:
            return jsonify({
                'success': False,
                'message': '参数不完整'
            }), 400

        # 3. 准备文件路径
        entry = file.filename
        file_path = os.path.join(DOCUMENTS_DIR, entry)

        # 【逻辑修正 1/4】：在保存文件前，增加重名检测，避免覆盖
        if os.path.exists(file_path):
            return jsonify({
                'success': False,
                'message': f'文件 "{entry}" 已存在，无法重复上传。'
            }), 409  # 使用 HTTP 409 Conflict 状态码

        # 4. 保存文件到知识库目录 (这部分逻辑是正确的)
        file.save(file_path)
        # 从文件名获取真实的扩展名
        file_ext = os.path.splitext(entry)[1].lower()
        # 定义支持的类型映射，将前端传来的 file_type 与实际文件扩展名关联
        supported_types = {
            'text': ['.txt'],
            'pdf': ['.pdf'],
            'docx': ['.docx']
        }

        if file_type not in supported_types or file_ext not in supported_types[file_type]:
            # 【逻辑修正 3/4】：处理不支持的文件类型时，删除已保存的文件
            os.remove(file_path)
            return jsonify({
                'success': False,
                'message': f'文件类型不匹配或不支持。请上传类型为 {file_type} 的文件（如: {", ".join(supported_types[file_type])}）。'
            }), 415 # HTTP 415 Unsupported Media Type

        # 5. 根据 file_type 加载文件 (这部分逻辑是正确的)
        if file_type == 'text':
            encodings = ['utf-8', 'gbk', 'gb2312', 'big5', 'ANSI']  # 尝试多种编码
            for encoding in encodings:
                try:
                    print(f"尝试使用 {encoding} 编码加载文件")
                    loader = TextLoader(file_path, encoding=encoding)
                    docs = loader.load()
                    break  # 若加载成功，跳出循环
                except Exception as e:
                    print(f"使用 {encoding} 编码加载文件失败: {str(e)}")
                    if encoding == encodings[-1]:  # 所有编码都尝试过仍失败
                        os.remove(file_path)  # 删除已保存的文件
                        return jsonify({
                            'success': False,
                            'message': f'无法加载文件，可能是编码问题，错误信息: {str(e)}'
                        }), 500
        elif file_type == 'pdf':
            loader = PyPDFLoader(file_path)
            docs = loader.load()
        elif file_type == 'docx':  # 新增 docx 加载逻辑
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
            docs = loader.load()

         # 新增：检查文档内容是否为空
        if not docs or all(not doc.page_content.strip() for doc in docs):
            os.remove(file_path)
            return jsonify({
                'success': False,
                'message': f'文件 "{entry}" 内容为空，请上传有实际内容的文件。'
            }), 400
    
        # 6. 记录文件元信息 (这部分逻辑是正确的)
        file_info = {
            'original_filename': entry,
            'type': file_type,
            'SM': SM,  # 保留使用前端传来的 知识库说明
            'path': file_path
        }

        # 7. 文档分块 (这部分逻辑是正确的)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        splits = text_splitter.split_documents(docs)
        for doc in splits:
            doc.metadata["filename"] = entry

        # 8. 向量库新增文档 
        vectorstore.add_documents(splits)
        # 9. 更新 links.json 
        if os.path.exists(LINKS_FILE):
            with open(LINKS_FILE, 'r', encoding='utf-8') as f:
                existing = json.load(f)
        else:
            existing = []
        existing.append(file_info)
        with open(LINKS_FILE, 'w', encoding='utf-8') as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)

        print(f"✅ 文件 {entry} 处理完成（复制+向量+记录）")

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


# 新增删除接口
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
#知识库删除
def delete_resource_by_name(target_name):
    """
    通过 links.json 中的 name 联动删除：
    1. documents 目录下的对应文件
    2. links.json 中的对应记录
    3. 向量数据库中对应文件的向量数据
    """
    # ---------- 步骤1：读取 links.json，找到目标记录 ----------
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

    # ---------- 步骤2：构建文件名，删除 documents 中的文件 ----------
    filename = f"{target_name}"
    file_path = os.path.join(documents_dir, filename)

    if os.path.exists(file_path):
        os.remove(file_path)
        print(f"✅ 已删除 documents 中的文件：{filename}")
    else:
        print(f"⚠️ documents 中不存在文件：{filename}（跳过删除）")

    # ---------- 步骤3：从 links.json 中删除目标记录 ----------
    links.pop(target_idx)
    with open(links_file, "w", encoding="utf-8") as f:
        json.dump(links, f, ensure_ascii=False, indent=2)
    print(f"✅ 已从 links.json 中删除 name 为 {target_name} 的记录")

    # ---------- 步骤4：删除向量数据库中对应文件的向量数据 ----------
    try:
        # 移除 include=["ids"]，直接获取结果（默认包含 ids）
        matching_result = vectorstore._collection.get(  # 用原生集合对象的 get 方法
            where={"filename": filename}  # 用 where 筛选
        )
        ids_to_delete = matching_result["ids"]  # 直接从结果中提取 ids

        if ids_to_delete:
            vectorstore.delete(ids=ids_to_delete)
            print(f"✅ 已删除向量库中 {len(ids_to_delete)} 条相关数据")
        else:
            print(f"⚠️ 向量库中未找到与 {filename} 相关的文档")
    except Exception as e:
        print(f"❌ 删除向量库数据失败：{e}")
        return False
    return True
#
#  知识库查询接口
def query_rag(message):

    try:
        # result = rag_chain.invoke(message)
        docs_with_score = vectorstore.similarity_search_with_score(message, k=1)
        if docs_with_score:
            # 获取最高相似度评分
            _, score = docs_with_score[0]
            # 归一化相似度评分（Chroma 返回的是距离，需转换为相似度）
            similarity = 1 - score
            print(f"相似度: {similarity}")

            if similarity < 0.05:
                result = message+"你是精英AI企业AI助手，你可以回答用户的问题，但是你没有找到相关的知识，你会向用户提供一些建议。"
                return result
            else:
                # 相似度足够，正常处理
                documents = retriever.invoke(message)
                result = "\n".join([doc.page_content for doc in documents])
                print("发送的消息为"+result)
                return result

        else:
            result = message+"你是精英AI企业AI助手，你可以回答用户的问题，但是你没有找到相关的知识，你会向用户提供一些建议。"
            return result
    except Exception as e:
        # db.session.rollback()  # 异常回滚
        return jsonify({"error": f"处理失败：{str(e)}"}), 500


# 知识库列表接口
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
                'id': idx,  # ID
                'name': link.get('original_filename', ''),  # 名称
                'type': link.get('type', ''),  # 类型
                'SM': link.get('SM', ''),  # 知识库说明
                'operations': ['download', 'delete']  # 操作，这里示例给出下载和删除，可按需调整
            })

        return jsonify({
            'success': True,
            'data': files
        })
    except Exception as e:
        import traceback
        traceback.print_exc()  # 打印完整的异常堆栈
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500

@app.route('/api/knowledge/download/<path:filename>', methods=['GET'])
def downloadResource(filename):
    try:
        return send_from_directory(DOCUMENTS_DIR, filename, as_attachment=True)
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'下载失败: {str(e)}'
        }), 500


# 原有：主函数（移除错误的get_session_id调用）
if __name__ == '__main__':
    init_chramo()
    # processed_message = query_rag("你知道精英微子科技吗？")
    # print('处理后的消息------------------------------------------------：', processed_message)
    socketio.run(app, host='0.0.0.0', port=5174, debug=True)
