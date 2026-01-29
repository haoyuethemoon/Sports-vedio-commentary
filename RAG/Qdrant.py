from qdrant_client import QdrantClient, models
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from Logger import logger
from langchain_community.embeddings import HuggingFaceEmbeddings
from EmbeddingModel.SPLADEEmbeddings import SPLADEEmbeddings
from langchain_core.documents import Document
from environment import env


class QdrantDB:
    def __init__(self,
                 collection_name,
                 local_embedding_model_path,
                 url
                 ):
        '''

        :param url: Qdrant服务器网址，默认使用本地服务器
        :param logger:记录日志
        '''
        self.url = url
        self.client = None
        self.logger = logger
        self.collection_name = collection_name
        self.embedding = None
        self.sparse_embedding = None
        self.local_embedding_model_path = local_embedding_model_path
        self.vector_store = None
        self.init_qdrant()

    def init_qdrant(self):
        try:
            # 初始化embedding模型
            if self.local_embedding_model_path != None:
                # 从本地文件加载模型
                self.embedding = HuggingFaceEmbeddings(model_name=self.local_embedding_model_path,
                                                       model_kwargs={'device': 'cpu'},
                                                       encode_kwargs={'normalize_embeddings': True})
                self.logger.info(f"✅ 成功从本地路径加载嵌入模型: {self.local_embedding_model_path}")
            else:
                self.logger.warning("❌ Qdrant无法获取有效的本地嵌入模型路径，使用默认模型：all-MiniLM-L6-v2")
                self.embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2",
                                                       model_kwargs={'device': 'cpu'},
                                                       encode_kwargs={'normalize_embeddings': True})
            # self.sparse_embedding = FastEmbedSparse(model_name="Qdrant/bm25",
            #                                         language="chinese")
            self.sparse_embedding = SPLADEEmbeddings(model_name="BAAI/bge-m3")
            self.logger.info("成功加载bm25模型")

            #连接Qdrant服务器
            self.client = QdrantClient(self.url)
            self.logger.info(f"服务器连接成功")
            #检查collection是否存在
            if not self.check_collection_exist(self.collection_name):
                self.create_collection(collection_name=self.collection_name)
            self.logger.info("Qdrant初始化成功")

            #初始化langchain架构的vector_store
            self.vector_store = QdrantVectorStore(
                client=self.client,
                collection_name=self.collection_name,
                embedding=self.embedding,
                sparse_embedding=self.sparse_embedding,
                retrieval_mode=RetrievalMode.SPARSE
            )
            self.logger.info("Qdrant_Vector_Store初始化成功")
        except Exception as e:
            self.logger.error(f"Qdrant初始化失败：{str(e)}")
            raise

    def initial_qdrant_retriever(self):
        '''
        LangChainQA链需要的retriever
        :return:
        '''
        retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 10}
        )
        return retriever

    def check_collection_exist(self, collection_name: str):
        try:
            return self.client.collection_exists(collection_name)
        except Exception as e:
            self.logger.error(f"查询{collection_name}失败：{str(e)}")

    def create_collection(self, collection_name):
        try:
            if (self.client.collection_exists(collection_name)):
                self.logger.waring(f"{collection_name}集合已经存在")
            else:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(size=env.embedding_dimension,
                                                       distance=models.Distance.COSINE),
                    sparse_vectors_config={
                        "langchain-sparse": models.SparseVectorParams(
                            index=None,
                            modifier=models.Modifier.IDF)
                    }
                )
                self.logger.info(f"成功创建{collection_name}集合")
        except Exception as e:
            self.logger.error(f"{collection_name}集合创建失败：{str(e)}")

    def create_dense_sparse_vector(self, doc: Document):
        '''
        把标题和内容结合在一起然后进行embedding
        :param doc:
        :return:
        '''
        try:
            # section_body = ""
            # # 处理元数据
            # for key, value in section.metadata.items():
            #     section_body += f"{str(key)}: "  # 拼接键
            #     if isinstance(value, list):  # 正确判断列表类型
            #         # 拼接列表中的每个元素
            #         section_body += "，".join(str(heading) for heading in value) + "。"
            #     else:
            #         section_body += f"{str(value)} "  # 拼接非列表值
            # # 拼接文档内容
            # section_body += f". {section.page_content}"
            # debug: 查看拼接结果
            # logger.info(str(section_body))

            # 将metadata的字段拼接在一起
            metadata = ""
            for key, value in doc.metadata.items():
                metadata += str(key) + ": "
                if isinstance(value, list):
                    for k in value:
                        metadata += str(k) + " "
                else:
                    metadata += str(value)
                metadata += ";"

            doc.page_content = doc.page_content + metadata
            #logger.info(str(doc.metadata))
            # 生成稠密和稀疏向量
            dense = self.embedding.embed_query(doc.page_content)
            sparse = self.sparse_embedding.embed_query(metadata)
            # sparse = {
            #     "indices": sparse.indices,  # list[int]
            #     "values": sparse.values  # list[float]
            # }
            return dense, sparse
        except Exception as e:
            self.logger.error(f"embedding失败：{str(e)}，内容：{doc.page_content}，元数据：{doc.metadata}")
            raise

    def create_qdrant_points(self, documents):
        points = []
        try:
            self.point_id = self.client.count(
                collection_name=self.collection_name,
                exact=True
            ).count
            for doc in documents:
                dense_vector, sparse_vector = self.create_dense_sparse_vector(doc)
                metadata = doc.metadata
                content = doc.page_content
                point = models.PointStruct(
                    id=self.point_id,
                    vector={
                        "": dense_vector,
                        "langchain-sparse": sparse_vector
                    },
                    payload={
                        "page_content": content,
                        "metadata": metadata
                    }
                )
                self.point_id += 1
                points.append(point)
            self.logger.info(f"成功创建{len(points)}个points")
        except Exception as e:
            self.logger.error(f"创建point失败：{str(e)}")
            raise
        return points

    def insert_points(self, documents):
        try:
            if self.check_collection_exist(self.collection_name):
                #插入向量
                # id_start = self.client.count(
                #     collection_name=self.collection_name,
                #     exact=True
                # ).count
                # id_end = id_start + len(chunks)
                #langchain架构的插入point，不支持headings和content分别进行稀疏向量编码和稠密向量编码
                # self.vector_store.add_documents(documents=chunks,
                #                                 ids=[id for id in range(id_start, id_end)])
                points = self.create_qdrant_points(documents)
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points
                )
            else:
                self.logger.error(f"{self.collection_name}不存在，请检查collection_name")
        except Exception as e:
            self.logger.error(f"插入向量失败：{str(e)}")
