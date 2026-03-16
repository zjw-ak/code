import numpy as np
import chromadb
from typing import List, Dict, Tuple
from transformers import AutoTokenizer, AutoModel
import torch
from config import config, log_stage

class BrainLikeChromaManager:
    def __init__(self):
        # 加载BGE-M3模型
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(config.BGE_MODEL_PATH)
            self.model = AutoModel.from_pretrained(config.BGE_MODEL_PATH)
            # 设置为推理模式
            self.model.eval()
            log_stage("加载BGE-M3", "模型加载完成")
        except Exception as e:
            log_stage("加载BGE-M3失败", str(e))
            raise e
        
        # 初始化Chroma
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.memory_collection = self.chroma_client.get_or_create_collection(
            name="brain_memory",
            metadata={"hnsw:space": "cosine"}
        )
        self.knowledge_collection = self.chroma_client.get_or_create_collection(
            name="brain_knowledge",
            metadata={"hnsw:space": "cosine"}
        )
        log_stage("Chroma初始化", "集合创建/加载完成")

    def text2vec(self, text: str) -> np.ndarray:
        """文本转向量（支持量化）"""
        try:
            if not text.strip():
                return np.zeros(1024)  # 空文本返回零向量
            
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            )
            with torch.no_grad():
                outputs = self.model(**inputs)
                # 取CLS token的向量
                vec = outputs.last_hidden_state[:, 0, :].numpy()
                # 归一化
                vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)
                vec = vec.squeeze()
            
            # 量化为int8
            if config.VECTOR_QUANTIZE:
                vec = (vec * 127).astype(np.int8)
            
            log_stage("文本转向量", f"长度{len(text)}，维度{vec.shape}，量化{config.VECTOR_QUANTIZE}")
            return vec
        except Exception as e:
            log_stage("文本转向量失败", str(e))
            raise e

    def add_memory_vector(self, mem_id, text: str, user_id: str = "user_001"):
        """添加普通记忆向量"""
        try:
            mem_id = str(mem_id)
            vec = self.text2vec(text)
            self.memory_collection.add(
                ids=[mem_id],
                embeddings=[vec.tolist()],
                metadatas=[{"user_id": user_id}],
                documents=[text]
            )
            log_stage("添加记忆向量", f"ID：{mem_id}")
        except Exception as e:
            log_stage("添加记忆向量失败", str(e))
            raise e

    def add_knowledge_vector(self, mem_id, content: str, doc_id, chunk_index: int, user_id: str = "user_001"):
        """添加知识切片向量"""
        try:
            mem_id = str(mem_id)
            doc_id = str(doc_id)
            vec = self.text2vec(content)
            self.knowledge_collection.add(
                ids=[mem_id],
                embeddings=[vec.tolist()],
                metadatas=[{
                    "user_id": user_id,
                    "doc_id": doc_id,
                    "chunk_index": chunk_index
                }],
                documents=[content]
            )
            log_stage("添加知识向量", f"切片ID：{mem_id}，文档ID：{doc_id}")
        except Exception as e:
            log_stage("添加知识向量失败", str(e))
            raise e
            
    def search_semantic_with_score(self, query_text: str, user_id: str, top_k: int = 5) -> Tuple[List[Dict], List[Dict]]:
        """语义检索（知识+记忆）"""
        try:
            query_vec = self.text2vec(query_text)
            
            # 检索知识切片
            knowledge_results = self.knowledge_collection.query(
                query_embeddings=[query_vec.tolist()],
                n_results=top_k,
                where={"user_id": user_id}
            )
            knowledge_list = []
            for i in range(len(knowledge_results["ids"][0])):
                knowledge_list.append({
                    "mem_id": knowledge_results["ids"][0][i],
                    "content": knowledge_results["documents"][0][i],
                    "similarity": 1 - knowledge_results["distances"][0][i],  # 距离转相似度
                    "metadata": knowledge_results["metadatas"][0][i],
                    "type": "knowledge"
                })
            
            # 检索普通记忆
            memory_results = self.memory_collection.query(
                query_embeddings=[query_vec.tolist()],
                n_results=top_k,
                where={"user_id": user_id}
            )
            memory_list = []
            for i in range(len(memory_results["ids"][0])):
                memory_list.append({
                    "mem_id": memory_results["ids"][0][i],
                    "content": memory_results["documents"][0][i],
                    "similarity": 1 - memory_results["distances"][0][i],
                    "metadata": memory_results["metadatas"][0][i],
                    "type": "scene"
                })
            
            log_stage("语义检索", f"知识{len(knowledge_list)}条，记忆{len(memory_list)}条")
            return knowledge_list, memory_list
        except Exception as e:
            log_stage("语义检索失败", str(e))
            raise e

    def fuse_triple_association(self, query_text: str, user_id: str, prev_mem_id: str = None) -> List[Dict]:
        """三重关联融合检索（语义+顺序）- 核心修正：直接取上一条记忆本身"""
        try:
            # 1. 语义检索
            knowledge_list, memory_list = self.search_semantic_with_score(query_text, user_id)
            
            # 2. 顺序关联检索（修正核心逻辑：直接取prev_mem_id对应的记忆）
            from mysql_manager import mysql_manager
            sequential_list = []
            if prev_mem_id:
                # 直接获取上一条记忆（prev_mem_id对应的内容）
                prev_memory = mysql_manager.get_memory_by_id(prev_mem_id)
                if prev_memory and not prev_memory["is_forgotten"]:
                    sequential_list.append({
                        "mem_id": prev_memory["mem_id"],
                        "content": prev_memory["user_input"] + "→" + prev_memory["ai_response"],
                        "weight": prev_memory["weight"],
                        "similarity": 0.95,  # 顺序关联的记忆相似度设为高值
                        "memory_type": prev_memory["memory_type"]
                    })
            
            # 3. 融合结果（权重*相似度排序）
            all_results = []
            # 处理知识切片
            for k in knowledge_list:
                mem = mysql_manager.get_memory_by_id(k["mem_id"])
                if mem:
                    all_results.append({
                        "mem_id": mem["mem_id"],
                        "content": mem.get("content_summary", ""),
                        "content_summary": mem.get("content_summary", ""),
                        "weight": mem["weight"],
                        "similarity": k["similarity"],
                        "memory_type": mem["memory_type"]
                    })
            
            # 处理普通记忆
            for m in memory_list:
                mem = mysql_manager.get_memory_by_id(m["mem_id"])
                if mem and not mem["is_forgotten"]:
                    all_results.append({
                        "mem_id": mem["mem_id"],
                        "content": mem["user_input"] + mem["ai_response"],
                        "content_summary": mem.get("content_summary", ""),
                        "weight": mem["weight"],
                        "similarity": m["similarity"],
                        "memory_type": mem["memory_type"]
                    })
            
            # 处理顺序记忆（上一条对话记忆）
            for s in sequential_list:
                if s not in all_results:
                    all_results.append(s)
            
            # 按权重*相似度排序
            all_results.sort(key=lambda x: x["weight"] * x["similarity"], reverse=True)
            
            log_stage("融合检索", f"语义+顺序关联，结果数：{len(all_results)}")
            return all_results[:5]  # 取前5条
        except Exception as e:
            log_stage("融合检索失败", str(e))
            raise e