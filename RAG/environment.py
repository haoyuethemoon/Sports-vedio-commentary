import os
from dotenv import load_dotenv, dotenv_values, set_key
from Logger import logger

class EnvironmentLoader:
    def __init__(self):
        self.qwen_api_key = None
        self.local_embedding_model_path = None
        self.qdrant_url = None
        self.qdrant_collection_name = None
        self.llm_model_name = None
        self.llm_model_url = None
        self.qdrant_point_id = None
        self.embedding_dimension = None
        self.load_env()

    def load_env(self):
        """加载并验证环境变量"""
        load_dotenv()

        # 加载核心环境变量
        self.qwen_api_key = os.getenv("QWEN_API_KEY")
        self.local_embedding_model_path = os.getenv("LOCAL_EMBEDDING_MODEL_PATH")
        self.embedding_dimension = int(os.getenv("EMBEDDING_DIMENSION"))
        self.qdrant_url = os.getenv("QDRANT_URL")
        self.qdrant_collection_name = os.getenv("QDRANT_COLLECTION_NAME")
        self.llm_model_name = os.getenv("LLM_MODEL_NAME")
        self.llm_model_url = os.getenv("LLM_MODEL_URL")
        # self.qdrant_point_id = int(os.getenv("QDRANT_POINT_ID"))

        # 验证和日志输出
        if not self.qwen_api_key:
            logger.warning("API_KEY 环境变量未设置，请检查环境变量配置文件")
            raise RuntimeError("API_KEY 环境变量未设置，请检查环境变量配置文件")

        if not self.llm_model_name:
            logger.error("LLM_MODEL_NAME 环境变量未设置，请检查环境变量配置文件")
            raise RuntimeError("LLM_MODEL_NAME 环境变量未设置，请检查环境变量配置文件")

        if self.local_embedding_model_path:
            if os.path.exists(self.local_embedding_model_path):
                logger.info(f"从环境变量获取到本地嵌入模型路径: {self.local_embedding_model_path}")
            else:
                logger.warning(f"本地嵌入模型路径不存在: {self.local_embedding_model_path}")
        else:
            logger.warning("未在环境变量中找到本地嵌入模型路径(LOCAL_EMBEDDING_MODEL_PATH)")

        if not self.embedding_dimension:
            logger.error("EMBEDDING_DIMENSION 环境变量未设置，请检查环境变量配置文件")
            raise RuntimeError("EMBEDDING_DIMENSION 环境变量未设置，请检查环境变量配置文件")

        if not self.qdrant_url:
            logger.error("QDRANT_URL 环境变量未设置，请检查环境变量配置文件")
            raise RuntimeError("QDRANT_URL 环境变量未设置，请检查环境变量配置文件")

        if not self.qdrant_collection_name:
            logger.error("QDRANT_COLLECTION_NAME 环境变量未设置，请检查环境变量配置文件")
            raise RuntimeError("QDRANT_COLLECTION_NAME 环境变量未设置，请检查环境变量配置文件")

        logger.info("环境变量加载成功")

    def update_env_variable(self, key:str, value:str, env_file_path: str = ".env") -> bool:
        try:
            # 确保.env文件存在
            if not os.path.exists(env_file_path):
                with open(env_file_path, 'w', encoding='utf-8') as f:
                    pass  # 创建空文件

            # 使用dotenv的set_key方法更新键值对
            # 该方法会自动处理文件存在性和键的替换/新增
            set_key(
                dotenv_path=env_file_path,
                key_to_set=key,
                value_to_set=value,
                quote_mode='always'  # 始终添加引号，避免值中特殊字符导致的问题
            )

            # 验证是否成功写入
            updated_values = dotenv_values(env_file_path)
            logger.info(f"{__file__}：{key}成功更新为{value}，已写入{env_file_path}")
            return updated_values.get(key) == value

        except Exception as e:
            logger.error(f"更新环境变量失败: {str(e)}")
            return False

env = EnvironmentLoader()