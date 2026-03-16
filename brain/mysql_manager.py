import pymysql
from datetime import datetime
from config import config, log_stage
from utils import calculate_decay_weight

class BrainLikeMySQLManager:
    def __init__(self):
        # MySQL基础连接配置
        self.db_config = {
            'host': config.MYSQL_HOST,
            'port': config.MYSQL_PORT,
            'user': config.MYSQL_USER,
            'password': config.MYSQL_PASSWORD,
            'database': config.MYSQL_DB,
            'charset': 'utf8mb4',
            'cursorclass': pymysql.cursors.DictCursor
        }
        self.conn = None
        self.cursor = None

    # 建立基础连接
    def _connect(self):
        try:
            if not self.conn or not self.conn.open:
                self.conn = pymysql.connect(**self.db_config)
                self.cursor = self.conn.cursor()
            log_stage("MySQL连接", "成功建立/复用连接")
        except Exception as e:
            log_stage("MySQL连接失败", str(e))
            raise e

    # 关闭基础连接
    def _disconnect(self):
        if self.cursor:
            self.cursor.close()
            self.cursor = None
        if self.conn:
            self.conn.close()
            self.conn = None
        log_stage("MySQL连接", "已关闭")

    # 适配app.py的退出调用
    def close_pool(self):
        self._disconnect()

    # 添加记忆（含顺序关联更新）
    def add_memory(self, user_id, memory_type, user_input=None, ai_response=None, 
                content_summary=None, document_id=None, chunk_index=None, topic_id=None,
                prev_mem_id=None):
        try:
            self._connect()
            # 初始化权重：知识切片1.0，情景记忆取配置值
            weight = 1.0 if memory_type == 'knowledge' else config.MEMORY_INIT_WEIGHT
            now = datetime.now()
            
            # 插入新记忆
            sql = """
                INSERT INTO brain_memory 
                (user_id, memory_type, user_input, ai_response, content_summary, 
                document_id, chunk_index, topic_id, prev_mem_id, weight, create_time, update_time)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """
            self.cursor.execute(sql, (
                user_id, memory_type, user_input, ai_response, content_summary,
                document_id, chunk_index, topic_id, prev_mem_id, weight, now, now
            ))
            self.conn.commit()
            new_mem_id = self.cursor.lastrowid

            # 更新上一条记忆的next_mem_id（顺序关联）
            if prev_mem_id:
                update_sql = "UPDATE brain_memory SET next_mem_id = %s WHERE mem_id = %s"
                self.cursor.execute(update_sql, (new_mem_id, prev_mem_id))
                self.conn.commit()

            log_stage("添加记忆", f"成功，ID：{new_mem_id}，关联上一条：{prev_mem_id}")
            return new_mem_id
        except Exception as e:
            if self.conn:
                self.conn.rollback()
            log_stage("添加记忆失败", str(e))
            raise e
        finally:
            self._disconnect()

    # 添加知识切片（封装add_memory）
    def add_knowledge_chunk(self, doc_id, chunk_index, content, content_summary, user_id, version=None):
        return self.add_memory(
            user_id=user_id,
            memory_type='knowledge',
            content_summary=content_summary,
            document_id=doc_id,
            chunk_index=chunk_index
        )

    # 添加文档记录
    def add_document(self, file_name, file_path, file_size, file_type, user_id):
        try:
            self._connect()
            sql = """
                INSERT INTO brain_document 
                (file_name, file_path, file_size, file_type, user_id, 
                 chunk_count, is_archived, upload_time)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """
            self.cursor.execute(sql, (
                file_name, file_path, file_size, file_type, user_id,
                0, 0, datetime.now()
            ))
            self.conn.commit()
            doc_id = self.cursor.lastrowid
            log_stage("添加文档", f"成功，ID：{doc_id}")
            return doc_id
        except Exception as e:
            if self.conn:
                self.conn.rollback()
            log_stage("添加文档失败", str(e))
            raise e
        finally:
            self._disconnect()

    # 查询记忆列表（含自动权重衰减）
    def search_memories(self, user_id, memory_type=None, keyword=None, is_forgotten=0, topic_id=None):
        try:
            self._connect()
            # 1. 基础查询
            sql = "SELECT * FROM brain_memory WHERE user_id = %s AND is_forgotten = %s"
            params = [user_id, is_forgotten]
            
            if memory_type:
                sql += " AND memory_type = %s"
                params.append(memory_type)
            if keyword:
                sql += " AND (user_input LIKE %s OR ai_response LIKE %s OR content_summary LIKE %s)"
                keyword_param = f"%{keyword}%"
                params.extend([keyword_param, keyword_param, keyword_param])
            if topic_id:
                sql += " AND topic_id = %s"
                params.append(topic_id)
            
            sql += " ORDER BY update_time DESC"
            self.cursor.execute(sql, params)
            memories = self.cursor.fetchall()

            # 2. 自动更新权重衰减+遗忘标记
            for mem in memories:
                new_weight, is_forgotten_flag = calculate_decay_weight(
                    original_weight=mem["weight"],
                    create_time=mem["create_time"]
                )
                # 更新数据库
                update_sql = """
                    UPDATE brain_memory 
                    SET weight = %s, is_forgotten = %s, update_time = %s 
                    WHERE mem_id = %s
                """
                self.cursor.execute(update_sql, (
                    new_weight,
                    1 if is_forgotten_flag else 0,
                    datetime.now(),
                    mem["mem_id"]
                ))
                # 更新内存数据
                mem["weight"] = new_weight
                mem["is_forgotten"] = 1 if is_forgotten_flag else 0

            self.conn.commit()
            log_stage("查询记忆", f"成功，数量：{len(memories)}，已自动更新权重衰减")
            return memories
        except Exception as e:
            log_stage("查询记忆失败", str(e))
            raise e
        finally:
            self._disconnect()

    # 根据ID获取单个记忆
    def get_memory_by_id(self, mem_id):
        try:
            self._connect()
            sql = "SELECT * FROM brain_memory WHERE mem_id = %s"
            self.cursor.execute(sql, [mem_id])
            memory = self.cursor.fetchone()
            log_stage("获取记忆", f"成功，ID：{mem_id}")
            return memory
        except Exception as e:
            log_stage("获取记忆失败", str(e))
            raise e
        finally:
            self._disconnect()

    # 更新记忆权重
    def update_memory_weight(self, mem_id, new_weight):
        try:
            self._connect()
            sql = """
                UPDATE brain_memory 
                SET weight = %s, update_time = %s 
                WHERE mem_id = %s
            """
            self.cursor.execute(sql, (new_weight, datetime.now(), mem_id))
            self.conn.commit()
            affected = self.cursor.rowcount
            log_stage("更新权重", f"成功，ID：{mem_id}，权重：{new_weight}")
            return affected > 0
        except Exception as e:
            if self.conn:
                self.conn.rollback()
            log_stage("更新权重失败", str(e))
            raise e
        finally:
            self._disconnect()

    # 删除记忆（软删除/硬删除）
    def delete_memory(self, mem_id, hard_delete=False):
        try:
            self._connect()
            if hard_delete:
                sql = "DELETE FROM brain_memory WHERE mem_id = %s"
                self.cursor.execute(sql, [mem_id])
            else:
                sql = """
                    UPDATE brain_memory 
                    SET weight = 0, is_forgotten = 1, update_time = %s 
                    WHERE mem_id = %s
                """
                self.cursor.execute(sql, (datetime.now(), mem_id))
            
            self.conn.commit()
            affected = self.cursor.rowcount
            log_stage("删除记忆", f"成功，ID：{mem_id}，硬删除：{hard_delete}")
            return affected > 0
        except Exception as e:
            if self.conn:
                self.conn.rollback()
            log_stage("删除记忆失败", str(e))
            raise e
        finally:
            self._disconnect()

    # 唤醒记忆（恢复初始权重）
    def wake_memory(self, mem_id):
        try:
            self._connect()
            self.cursor.execute("SELECT memory_type FROM brain_memory WHERE mem_id = %s", [mem_id])
            memory = self.cursor.fetchone()
            if not memory:
                log_stage("唤醒记忆失败", f"记忆ID {mem_id} 不存在")
                return False
            
            weight = config.MEMORY_INIT_WEIGHT if memory['memory_type'] == 'scene' else 1.0
            sql = """
                UPDATE brain_memory 
                SET weight = %s, is_forgotten = 0, update_time = %s 
                WHERE mem_id = %s
            """
            self.cursor.execute(sql, (weight, datetime.now(), mem_id))
            self.conn.commit()
            
            log_stage("唤醒记忆", f"成功，ID：{mem_id}，权重：{weight}")
            return True
        except Exception as e:
            if self.conn:
                self.conn.rollback()
            log_stage("唤醒记忆失败", str(e))
            raise e
        finally:
            self._disconnect()

    # 更新文档切片数量
    def update_doc_chunk_count(self, doc_id, chunk_count):
        try:
            self._connect()
            sql = "UPDATE brain_document SET chunk_count = %s WHERE doc_id = %s"
            self.cursor.execute(sql, (chunk_count, doc_id))
            self.conn.commit()
            log_stage("更新文档切片数", f"文档ID：{doc_id}，切片数：{chunk_count}")
            return True
        except Exception as e:
            if self.conn:
                self.conn.rollback()
            log_stage("更新切片数失败", str(e))
            raise e
        finally:
            self._disconnect()

# 全局实例
mysql_manager = BrainLikeMySQLManager()