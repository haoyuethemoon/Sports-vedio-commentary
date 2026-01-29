from langchain_core.embeddings import Embeddings
from FlagEmbedding import BGEM3FlagModel
import torch
import numpy as np


class SPLADEEmbeddings(Embeddings):
    def __init__(self, model_name="BAAI/bge-m3", device="cuda" if torch.cuda.is_available() else "cpu"):
        # 使用 FlagEmbedding 库加载模型
        self.model = BGEM3FlagModel(model_name, use_fp16=True, device=device)  # use_fp16 节省显存

    def embed_documents(self, texts):
        # 1. 获取模型原始输出
        embeddings = self.model.encode(texts, return_dense=True, return_sparse=True)
        sparse_data = embeddings['lexical_weights']  # 格式: [{token_id: weight}, ...]

        # 2. 转换为 Qdrant 格式
        qdrant_sparse_vectors = []
        for doc_sparse in sparse_data:
            # doc_sparse 是一个字典，例如 {'10': 2.1, '25': 0.5}
            # Qdrant 需要分开的 indices 和 values 列表
            indices = []
            values = []
            for token_id, weight in doc_sparse.items():
                indices.append(int(token_id))  # Qdrant 通常需要 int 类型的索引
                values.append(float(weight))  # 确保是 float 类型

            # 构造成 Qdrant 需要的 dict 格式
            qdrant_sparse_vectors.append({
                "indices": indices,
                "values": values
            })
        return qdrant_sparse_vectors

    def embed_query(self, text):
        # 查询逻辑通常一致，或者根据需要调整
        return self.embed_documents([text])[0]