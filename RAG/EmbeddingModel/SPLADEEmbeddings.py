from langchain_core.embeddings import Embeddings
from FlagEmbedding import BGEM3FlagModel
import torch


class QdrantSparseVector:
    """
    自定义类：用于欺骗 LangChain 和 Qdrant 客户端
    让它们认为这是一个稀疏向量对象
    """

    def __init__(self, indices, values):
        self.indices = indices
        self.values = values

    def tolist(self):
        """
        LangChain/Qdrant 序列化时会调用此方法
        必须返回一个包含 indices 和 values 的字典
        """
        return {
            "indices": self.indices,
            "values": self.values
        }


class SPLADEEmbeddings(Embeddings):
    def __init__(self, model_name="BAAI/bge-m3", device="cuda" if torch.cuda.is_available() else "cpu"):
        self.model = BGEM3FlagModel(model_name, use_fp16=True, device=device)

    def embed_documents(self, texts):
        embeddings = self.model.encode(texts, return_dense=True, return_sparse=True)
        sparse_data = embeddings['lexical_weights']

        # 关键修改点：不再返回字典列表，而是返回 QdrantSparseVector 对象列表
        vectors = []
        for doc_sparse in sparse_data:
            indices = []
            values = []
            for token_id, weight in doc_sparse.items():
                indices.append(int(token_id))
                values.append(float(weight))
            # 返回自定义对象，而不是字典
            vectors.append(QdrantSparseVector(indices, values))
        return vectors

    def embed_query(self, text):
        # 同样，返回自定义对象
        embedding = self.model.encode([text], return_dense=True, return_sparse=True)
        doc_sparse = embedding['lexical_weights'][0]

        indices = []
        values = []
        for token_id, weight in doc_sparse.items():
            indices.append(int(token_id))
            values.append(float(weight))

        return QdrantSparseVector(indices, values)  # 注意：这里返回对象，不是字典