import os
import uuid
import pymysql
from datetime import datetime
from flask import request, jsonify, render_template, send_file, send_from_directory
from werkzeug.utils import secure_filename

from config import config, log_stage, UPLOAD_DIR
from utils import (
    allowed_file, read_file_content, split_text_to_chunks,
    summarize_chunk, summarize_memories, call_deepseek_api,
    calculate_decay_weight
)
from mysql_manager import mysql_manager
from chroma_manager import BrainLikeChromaManager

# 初始化管理器
chroma_manager = BrainLikeChromaManager()

# 格式化文件大小
def format_file_size(bytes):
    if bytes < 1024:
        return f"{bytes} B"
    elif bytes < 1024 * 1024:
        return f"{bytes / 1024:.1f} KB"
    else:
        return f"{bytes / (1024 * 1024):.1f} MB"

# 路由注册
def register_routes(app):
    # 页面路由
    @app.route('/')
    def index():
        return render_template('index.html')

    @app.route('/knowledge')
    def knowledge():
        return render_template('knowledge.html')

    # 静态文件（前端资源）
    @app.route('/static/<path:path>')
    def send_static(path):
        return send_from_directory('static', path)

    # 查询单个记忆
    @app.route('/api/memory/<mem_id>', methods=['GET'])
    def get_memory(mem_id):
        try:
            memory = mysql_manager.get_memory_by_id(mem_id)
            return jsonify({"code": 200, "data": memory})
        except Exception as e:
            return jsonify({"code": 500, "msg": f"查询失败：{str(e)}"})

    # 查询记忆列表
    @app.route('/api/memories', methods=['GET'])
    def get_memories():
        try:
            user_id = request.args.get('user_id', 'user_001')
            memory_type = request.args.get('memory_type')
            keyword = request.args.get('keyword')
            is_forgotten = int(request.args.get('is_forgotten', 0))
            topic_id = request.args.get('topic_id')
            
            memories = mysql_manager.search_memories(
                user_id=user_id,
                memory_type=memory_type,
                keyword=keyword,
                is_forgotten=is_forgotten,
                topic_id=topic_id
            )
            return jsonify({"code": 200, "data": memories})
        except Exception as e:
            return jsonify({"code": 500, "msg": f"查询失败：{str(e)}"})

    # 更新记忆权重
    @app.route('/api/memory/<mem_id>/weight', methods=['PUT'])
    def update_memory_weight(mem_id):
        try:
            new_weight = float(request.json.get('new_weight'))
            success = mysql_manager.update_memory_weight(mem_id, new_weight)
            return jsonify({"code": 200 if success else 400, "data": {"success": success}})
        except Exception as e:
            return jsonify({"code": 500, "msg": f"更新失败：{str(e)}"})

    # 删除记忆
    @app.route('/api/memory/<mem_id>', methods=['DELETE'])
    def delete_memory(mem_id):
        try:
            hard_delete = request.args.get('hard_delete', 'false').lower() == 'true'
            success = mysql_manager.delete_memory(mem_id, hard_delete)
            return jsonify({"code": 200 if success else 400, "data": {"success": success}})
        except Exception as e:
            return jsonify({"code": 500, "msg": f"删除失败：{str(e)}"})

    # 唤醒记忆
    @app.route('/api/memory/<mem_id>/wake', methods=['POST'])
    def wake_memory(mem_id):
        try:
            success = mysql_manager.wake_memory(mem_id)
            return jsonify({"code": 200 if success else 400, "data": {"success": success}})
        except Exception as e:
            return jsonify({"code": 500, "msg": f"唤醒失败：{str(e)}"})

    # 刷新记忆列表
    @app.route('/api/memories/refresh', methods=['GET'])
    def refresh_memories():
        try:
            user_id = request.args.get('user_id', 'user_001')
            query_text = request.args.get('query_text', '')
            
            related_memories = chroma_manager.fuse_triple_association(
                query_text=query_text,
                user_id=user_id
            )
            print("关联记忆列表：", [mem["content_summary"] for mem in related_memories])
            return jsonify({"code": 200, "data": related_memories})
        except Exception as e:
            log_stage("刷新记忆失败", str(e))
            return jsonify({"code": 500, "msg": f"刷新失败：{str(e)}"})

    # 核心对话接口
    @app.route('/api/chat', methods=['POST'])
    def chat():
        try:
            user_input = request.json.get('user_input', '')
            user_id = request.json.get('user_id', 'user_001')
            prev_mem_id = request.json.get('prev_mem_id')
            topic_id = request.json.get('topic_id', str(uuid.uuid4()))
            
            if not user_input:
                return jsonify({"code": 400, "msg": "用户输入不能为空"})
            
            # 三重关联检索
            related_memories = chroma_manager.fuse_triple_association(
                query_text=user_input,
                user_id=user_id,
                prev_mem_id=prev_mem_id
            )
            
            # 强化记忆权重
            for mem in related_memories:
                if mem["memory_type"] != "knowledge":
                    new_weight = min(mem["weight"] + 0.2, config.MEMORY_MAX_WEIGHT)
                    mysql_manager.update_memory_weight(mem["mem_id"], new_weight)
            
            # 生成记忆摘要
            memory_summary = summarize_memories(related_memories)
            print("记忆摘要：", memory_summary)

            
            # 调用DeepSeek
            deepseek_response = call_deepseek_api(
                prompt=user_input,
                memory_summary=memory_summary,
                temperature=0.3
            )
            ai_response = deepseek_response["choices"][0]["message"]["content"]
            
            # 新增记忆
            new_mem_id = mysql_manager.add_memory(
                user_id=user_id,
                memory_type="scene",
                user_input=user_input,
                ai_response=ai_response,
                prev_mem_id=prev_mem_id,
                topic_id=topic_id
            )
            
            # 同步向量库
            chroma_manager.add_memory_vector(
                mem_id=new_mem_id,
                text=user_input + ai_response,
                user_id=user_id
            )
            
            return jsonify({
                "code": 200,
                "data": {
                    "ai_response": ai_response,
                    "new_mem_id": new_mem_id,
                    "topic_id": topic_id,
                    "related_memories": related_memories,
                    "memory_summary": memory_summary
                }
            })
        except Exception as e:
            log_stage("对话接口失败", str(e))
            return jsonify({"code": 500, "msg": f"对话失败：{str(e)}"})

    # 上传文档
    @app.route('/api/document/upload', methods=['POST'])
    def upload_document():
        try:
            if 'file' not in request.files:
                return jsonify({"code": 400, "msg": "未上传文件"})
            file = request.files['file']
            if file.filename == '':
                return jsonify({"code": 400, "msg": "文件名不能为空"})
            if not allowed_file(file.filename):
                return jsonify({"code": 400, "msg": "仅支持TXT/PDF/DOCX格式"})
            
            # 保存文件
            user_id = request.form.get('user_id', 'user_001')
            filename = secure_filename(file.filename)
            # 生成唯一文件名
            unique_filename = f"{user_id}_{uuid.uuid4()}_{filename}"
            file_path = UPLOAD_DIR / unique_filename
            file.save(str(file_path))
            
            # 获取文件信息
            file_size = os.path.getsize(str(file_path))
            file_type = filename.rsplit('.', 1)[1].lower()
            
            # 新增文档记录
            doc_id = mysql_manager.add_document(
                file_name=filename,
                file_path=str(file_path),
                file_size=file_size,
                file_type=file_type,
                user_id=user_id
            )
            
            # 处理切片
            content = read_file_content(str(file_path))
            chunks = split_text_to_chunks(content)
            chunk_ids = []
            
            # 新增切片记忆和向量
            for idx, chunk in enumerate(chunks):
                chunk_summary = summarize_chunk(chunk)
                chunk_id = mysql_manager.add_knowledge_chunk(
                    doc_id=doc_id,
                    chunk_index=idx,
                    content=chunk,
                    content_summary=chunk_summary,
                    user_id=user_id,
                    version="v1.0"
                )
                chroma_manager.add_knowledge_vector(
                    mem_id=chunk_id,
                    content=chunk,
                    doc_id=doc_id,
                    chunk_index=idx,
                    user_id=user_id
                )
                chunk_ids.append(chunk_id)
            
            # 更新文档切片数量
            mysql_manager.update_doc_chunk_count(doc_id, len(chunks))
            
            # 返回结果
            return jsonify({
                "code": 200,
                "data": {
                    "doc_id": doc_id,
                    "file_name": filename,
                    "file_path": str(file_path),
                    "file_size": format_file_size(file_size),
                    "file_type": file_type,
                    "chunk_count": len(chunks),
                    "chunk_ids": chunk_ids,
                    "upload_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
            })
        except Exception as e:
            log_stage("上传文档失败", str(e))
            return jsonify({"code": 500, "msg": f"上传失败：{str(e)}"})

    # 加载文档列表
    @app.route('/api/documents', methods=['GET'])
    def get_documents():
        try:
            user_id = request.args.get('user_id', 'user_001')
            keyword = request.args.get('keyword', '')
            
            # 基础连接查询文档
            conn = pymysql.connect(**mysql_manager.db_config)
            cursor = conn.cursor(pymysql.cursors.DictCursor)
            
            conditions = ["user_id = %s", "is_archived = 0"]
            params = [user_id]
            if keyword:
                conditions.append("file_name LIKE %s")
                params.append(f"%{keyword}%")
            
            sql = f"""
                SELECT doc_id, file_name, file_path, file_size, file_type, 
                       chunk_count, upload_time 
                FROM brain_document 
                WHERE {' AND '.join(conditions)} 
                ORDER BY upload_time DESC
            """
            cursor.execute(sql, params)
            documents = cursor.fetchall()
            
            # 格式化数据
            formatted_docs = []
            for doc in documents:
                # 查询前2个切片
                cursor.execute(
                    """
                    SELECT mem_id, content_summary, chunk_index 
                    FROM brain_memory 
                    WHERE document_id = %s AND memory_type = 'knowledge' 
                    ORDER BY chunk_index LIMIT 2
                    """,
                    (doc["doc_id"],)
                )
                chunks = cursor.fetchall()
                
                formatted_docs.append({
                    "doc_id": doc["doc_id"],
                    "file_name": doc["file_name"],
                    "file_type": doc["file_type"],
                    "file_size": doc["file_size"],
                    "upload_time": doc["upload_time"].strftime("%Y-%m-%d %H:%M:%S"),
                    "chunk_count": doc["chunk_count"],
                    "chunks": chunks
                })
            
            cursor.close()
            conn.close()
            return jsonify({"code": 200, "data": formatted_docs})
        except Exception as e:
            log_stage("加载文档列表失败", str(e))
            return jsonify({"code": 500, "msg": f"加载失败：{str(e)}"})

    # 查询文档切片
    @app.route('/api/document/<doc_id>/chunks', methods=['GET'])
    def get_document_chunks(doc_id):
        try:
            user_id = request.args.get('user_id', 'user_001')
            chunks = mysql_manager.search_memories(
                user_id=user_id,
                memory_type="knowledge",
                keyword=None,
                is_forgotten=0
            )
            doc_chunks = [c for c in chunks if c["document_id"] == int(doc_id)]
            doc_chunks.sort(key=lambda x: x["chunk_index"])
            
            return jsonify({"code": 200, "data": doc_chunks})
        except Exception as e:
            return jsonify({"code": 500, "msg": f"查询切片失败：{str(e)}"})

    # 下载原文档
    @app.route('/api/document/<doc_id>/download', methods=['GET'])
    def download_document(doc_id):
        try:
            conn = pymysql.connect(**mysql_manager.db_config)
            cursor = conn.cursor(pymysql.cursors.DictCursor)
            cursor.execute("SELECT file_name, file_path FROM brain_document WHERE doc_id = %s", (doc_id,))
            doc = cursor.fetchone()
            cursor.close()
            conn.close()
            
            if not doc or not os.path.exists(doc["file_path"]):
                return jsonify({"code": 404, "msg": "文档不存在"})
            
            return send_file(
                doc["file_path"],
                as_attachment=True,
                download_name=doc["file_name"],
                mimetype=f'application/{doc["file_name"].split(".")[-1]}'
            )
        except Exception as e:
            return jsonify({"code": 500, "msg": f"下载失败：{str(e)}"})

    # 下载单个切片
    @app.route('/api/memory/<mem_id>/download', methods=['GET'])
    def download_chunk(mem_id):
        try:
            memory = mysql_manager.get_memory_by_id(mem_id)
            if not memory or memory["memory_type"] != "knowledge":
                return jsonify({"code": 404, "msg": "知识切片不存在"})
            
            # 生成TXT内容
            chunk_content = f"""切片ID：{memory["mem_id"]}
文档ID：{memory["document_id"]}
切片序号：{memory["chunk_index"]}
创建时间：{memory["create_time"].strftime("%Y-%m-%d %H:%M:%S")}
内容摘要：{memory["content_summary"]}

===================== 切片内容 =====================
{memory.get("content", "")}
"""
            # 保存临时文件
            temp_file = UPLOAD_DIR / f"chunk_{mem_id}.txt"
            with open(temp_file, 'w', encoding='utf-8') as f:
                f.write(chunk_content)
            
            return send_file(
                str(temp_file),
                as_attachment=True,
                download_name=f"chunk_{mem_id}.txt"
            )
        except Exception as e:
            return jsonify({"code": 500, "msg": f"下载切片失败：{str(e)}"})

    # 删除文档（含关联的记忆切片）
    @app.route('/api/document/<doc_id>', methods=['DELETE'])
    def delete_document(doc_id):
        try:
            data = request.get_json()
            user_id = data.get('user_id', 'user_001')
            
            # 1. 删除关联的记忆切片
            mysql_manager._connect()
            # 删除该文档的所有知识切片
            mysql_manager.cursor.execute(
                "DELETE FROM brain_memory WHERE document_id = %s AND user_id = %s AND memory_type = 'knowledge'",
                (doc_id, user_id)
            )
            # 2. 删除文档记录
            mysql_manager.cursor.execute(
                "DELETE FROM brain_document WHERE doc_id = %s AND user_id = %s",
                (doc_id, user_id)
            )
            mysql_manager.conn.commit()
            mysql_manager._disconnect()

            # 3. 删除Chroma中的向量
            chroma_client = chromadb.PersistentClient(path="./chroma_db")
            knowledge_collection = chroma_client.get_collection("brain_knowledge")
            # 删除该文档的所有向量
            knowledge_collection.delete(
                where={"doc_id": str(doc_id), "user_id": user_id}
            )

            # 4. 删除本地文件
            # 先查询文件路径
            conn = pymysql.connect(**mysql_manager.db_config)
            cursor = conn.cursor(pymysql.cursors.DictCursor)
            cursor.execute("SELECT file_path FROM brain_document WHERE doc_id = %s", (doc_id,))
            doc = cursor.fetchone()
            cursor.close()
            conn.close()
            if doc and os.path.exists(doc["file_path"]):
                os.remove(doc["file_path"])

            log_stage("删除文档", f"文档ID：{doc_id}，用户ID：{user_id}")
            return jsonify({"code": 200, "msg": "删除成功"})
        except Exception as e:
            log_stage("删除文档失败", str(e))
            return jsonify({"code": 500, "msg": f"删除失败：{str(e)}"})