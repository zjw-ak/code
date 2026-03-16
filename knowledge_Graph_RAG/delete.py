
from flask import Flask, request, jsonify, render_template

import os

from langchain import hub
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
# 新增：飞书鉴权相关导入
from dotenv import load_dotenv, find_dotenv

from flask import send_file, after_this_request


# 在文件顶部新增
import json
import uuid
from datetime import datetime
from werkzeug.utils import secure_filename
from langchain_community.document_loaders import TextLoader, PyPDFLoader  # 新增
import shutil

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
    global vectorstore
    chroma_persist_dir = "./chroma_db"
    os.makedirs(chroma_persist_dir, exist_ok=True)
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=r"C:\Users\admin\Desktop\code_RAG\model\BAAI\bge-m3",
            model_kwargs={'device': 'cuda'},
            encode_kwargs={'normalize_embeddings': True}
        )
        vectorstore = Chroma(
            persist_directory=chroma_persist_dir,
            embedding_function=embeddings
        )
        print("✅ 向量库初始化成功")
    except Exception as e:
        print(f"❌ 向量库初始化失败：{e}")
        # 若 CUDA 不可用，可临时改为 CPU（测试用）
        # embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3", model_kwargs={'device': 'cpu'})

#显示知识库上传数据
def get_knowledge_list():
    try:
        # 1. 显示「知识库文档目录」下的所有文件
        print("\n📂 知识库文档目录（DOCUMENTS_DIR）中的文件：")
        for filename in os.listdir(DOCUMENTS_DIR):
            print(f"- {filename}")

        # 2. 读取并显示「links.json」中的记录
        if os.path.exists(LINKS_FILE):
            with open(LINKS_FILE, 'r', encoding='utf-8') as f:
                links = json.load(f)
            print("\n📄 links.json 中记录的文件信息：")
            for idx, link in enumerate(links, 1):
                # 注意键名要和 upload_file 中写入的一致（'name'/'type'）
                file_name = link.get('name', '未知名称')
                file_type = link.get('type', '未知类型')
                print(f"{idx}. 名称：{file_name}，类型：{file_type}")
        else:
            print(f"\n❌ {LINKS_FILE} 不存在（将在首次上传时自动创建）")
    except Exception as e:
        import traceback
        traceback.print_exc()  # 打印完整错误堆栈，便于调试


# 知识库文件上传

def upload_file():
    try:
        wenjian_dir = "./wenjian"
        os.makedirs(wenjian_dir, exist_ok=True)
        for entry in os.listdir(wenjian_dir):
            entry_path = os.path.join(wenjian_dir, entry)
            if os.path.isfile(entry_path):
                file_name, file_ext = os.path.splitext(entry)
                file_type = file_ext
                target_file = os.path.join(DOCUMENTS_DIR, entry)

                # 重名检测：跳过当前文件，而非终止函数
                if os.path.exists(target_file):
                    print(f"⚠️ 文件已存在，跳过：{entry}")
                    continue  # 仅跳过当前文件，继续处理下一个

                # 1. 记录文件元信息（用于 links.json）
                file_info = {
                    'name': file_name,
                    'type': file_type,
                }

                # 2. 复制文件到知识库目录
                file_path = os.path.join(DOCUMENTS_DIR, entry)
                shutil.copy(entry_path, file_path)

                # 3. 加载文件并分割为向量
                if file_type == '.txt':
                    loader = TextLoader(file_path, encoding='utf-8')
                elif file_type == '.pdf':
                    loader = PyPDFLoader(file_path)
                else:
                    print(f"❌ 不支持的文件类型：{file_type}，跳过 {entry}")
                    continue

                docs = loader.load()
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                splits = text_splitter.split_documents(docs)
                for doc in splits:
                    doc.metadata["filename"] = entry  # entry 是当前处理的文件名（如 "test.txt"）

                # 4. 向量库新增文档
                vectorstore.add_documents(splits)
                vectorstore.persist()

                # 5. 更新 links.json
                if os.path.exists(LINKS_FILE):
                    with open(LINKS_FILE, 'r', encoding='utf-8') as f:
                        existing = json.load(f)
                else:
                    existing = []
                existing.append(file_info)  # 单个文件，用 append 更直观
                with open(LINKS_FILE, 'w', encoding='utf-8') as f:
                    json.dump(existing, f, ensure_ascii=False, indent=2)

                print(f"✅ 文件 {entry} 处理完成（复制+向量+记录）")
        print("✨ 所有文件遍历完成（若有文件，已按上述逻辑处理）")
    except Exception as e:
        print(f"❌ 上传过程出错：{e}")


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
        if link.get("name") == target_name:
            target_entry = link
            target_idx = idx
            break

    if target_entry is None:
        print(f"❌ links.json 中未找到 name 为 {target_name} 的记录")
        return False

    # ---------- 步骤2：构建文件名，删除 documents 中的文件 ----------
    file_type = target_entry.get("type", "")
    filename = f"{target_name}{file_type}"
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
    # 通过“文件名元数据”查询所有相关向量文档的 ID
    matching_docs = vectorstore.similarity_search_with_score(
        query="",  # 空查询，仅用 filter 筛选
        filter={"filename": filename}
    )

    ids_to_delete = [doc.metadata.get("id") for doc, _ in matching_docs]
    if ids_to_delete:
        vectorstore.delete(ids=ids_to_delete)
        vectorstore.persist()  # 持久化删除操作（同步到磁盘）
        print(f"✅ 已删除向量数据库中 {len(ids_to_delete)} 条相关数据")
    else:
        print(f"⚠️ 向量数据库中未找到与 {filename} 相关的文档（跳过删除）")

    return True


# 原有：主函数（保留不修改）
if __name__ == '__main__':
    init_chramo()
   
