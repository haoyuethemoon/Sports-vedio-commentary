import os
from FileHandleAndTextSplitter.FileHandler import FileLoader
from Qdrant import QdrantDB
import streamlit as st
from langchain_classic.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from Logger import logger

from FileHandleAndTextSplitter.MyTextSplitter import MyTextSplitter
from environment import env  # 初始化环境加载器

class PythonRAGAssistant:
    def __init__(self, model_path=None):
        self.qa_chain = None  # 后面存 RetrievalQA 链条
        self.textsplitter = None
        self.documents = []  # 每本 PDF 的纯文本整段
        self.fileloader = None #文档处理器
        self.qdrant = QdrantDB(
            url=env.qdrant_url,
            collection_name=env.qdrant_collection_name,
            local_embedding_model_path=env.local_embedding_model_path
        )

    def load_documents(self, files):
        """加载并处理PDF文档"""
        self.documents = []
        if self.fileloader is None:
            try:
                self.fileloader = FileLoader(logger)
            except Exception as e:
                logger.error(f"文档处理初始化失败: {str(e)}")

        docs = self.fileloader.load_files(files)
        for doc in docs:
            self.documents.append(doc)
        return len(self.documents)

    def create_vector_store(self):
        """创建向量存储"""
        try:
            if not self.documents:
                raise ValueError("没有可处理的文档，请先加载PDF文件")

            # 根据文件类型分割文本
            self.textsplitter = MyTextSplitter(chunk_size=400, overlap=40)
            docs = self.documents
            for doc in docs:
                doc_type = doc["type"]
                filename = doc["title"]
                content = doc["content"]
                if doc_type == "txt":
                    result = self.textsplitter.recursive_split(content, filename)
                elif doc_type == "pdf":
                    result = self.textsplitter.recursive_split(content, filename)
                elif doc_type == "md":
                    result = self.textsplitter.split_markdown_with_headings(content, filename)
                self.qdrant.insert_points(result)
                logger.info(f"向量存储创建成功，包含 {len(result)} 个文本块")

        except Exception as e:
            logger.error(f"向量存储创建失败: {str(e)}")
            raise

    def initialize_qa_chain(self, api_key=None, model_url=None):
        """初始化问答链，支持离线LLM模型"""

        # 如果未提供API Key，使用环境变量中的
        if not api_key:
            api_key = env.qwen_api_key
            if not api_key:
                raise ValueError("API Key未提供，请在.env文件中设置或在界面中输入")

        try:
            # 使用OpenAI兼容接口初始化模型，支持本地部署的模型
            llm_params = {
                "api_key": api_key,
                "model": env.llm_model_name
            }

            # 优先使用界面提供的模型URL，其次是环境变量中的
            if model_url:
                llm_params["base_url"] = model_url
            elif env.llm_model_url:
                llm_params["base_url"] = env.llm_model_url
                logger.info(f"使用环境变量中的模型URL: {env.llm_model_url}")
            else:
                # 默认使用通义千问官方API地址
                llm_params["base_url"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
                logger.info("使用默认的通义千问官方API地址")

            # 初始化OpenAI兼容接口的模型
            llm = ChatOpenAI(**llm_params)

            # 创建检索问答链
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=self.qdrant.initial_qdrant_retriever(),
                return_source_documents=True
            )

            logger.info("问答链初始化成功")

        except Exception as e:
            logger.error(f"问答链初始化失败: {str(e)}")
            raise

    def get_answer(self, question):
        """获取问题的答案"""
        if not self.qa_chain:
            raise ValueError("问答链未初始化，请先初始化问答链")

        try:
            result = self.qa_chain.invoke({"query": question})
            logger.info(str(result["source_documents"]))
            # 提取相关信息
            answer = result["result"]
            source_documents = result["source_documents"]

            # 构建带有溯源的答案
            cited_answer = f"{answer}\n\n【知识来源】\n"
            for i, doc in enumerate(source_documents, 1):
                cited_answer += f"{i}. {doc.page_content[:100]}...\n"

            return cited_answer

        except Exception as e:
            logger.error(f"获取答案失败: {str(e)}")
            return f"抱歉，无法回答您的问题。错误信息: {str(e)}"


# 创建Streamlit界面
def create_streamlit_app():
    st.set_page_config(
        page_title="Python语法专属RAG助手",
        page_icon="🐍",
        layout="wide"
    )

    # 初始化环境加载器和RAG助手
    if "rag_assistant" not in st.session_state:
        try:
            st.session_state.rag_assistant = PythonRAGAssistant()
            st.success("✅ 成功初始化RAG助手，使用本地嵌入模型")
        except Exception as e:
            st.error(f"初始化RAG助手失败: {str(e)}")
            return

    # 从环境变量加载默认配置
    default_api_key = env.qwen_api_key or ""
    default_model_url = env.llm_model_url or ""
    local_embedding_path = env.local_embedding_model_path or ""

    st.title("🐍 Python语法专属RAG助手")
    st.markdown("### 专为Python学习者/开发者打造的精准知识点问答工具")

    # 显示当前使用的模型信息
    with st.expander("🔍 模型信息", expanded=False):
        st.info(f"当前使用的嵌入模型路径: {local_embedding_path or '未配置'}")
        if default_model_url:
            st.info(f"当前使用的LLM模型URL: {default_model_url}")

    # 侧边栏 - 上传PDF文档和API Key设置
    with st.sidebar:
        st.header("设置")

        # # API Key输入，默认值为从环境变量读取的值
        # qwen_api_key = st.text_input(
        #     "请输入模型API Key",
        #     type="password",
        #     placeholder="sk-xxxxxxxxxxxxxxxx",
        #     value=default_api_key  # 默认使用环境变量中的值
        # )
        #
        # # 添加模型URL输入，默认使用环境变量中的值
        # qwen_model_url = st.text_input(
        #     "请输入模型URL",
        #     placeholder="例如: http://localhost:8000/v1 或官方API地址",
        #     value=default_model_url,
        #     help="可设置为本地部署的模型服务地址，如未设置将使用环境变量中的LLM_MODEL_URL或默认地址"
        # )

        # 初始化问答链，传递模型URL
        st.session_state.rag_assistant.initialize_qa_chain(model_url=default_model_url)

        # PDF上传
        st.subheader("上传Python相关PDF文档")
        pdf_files = st.file_uploader(
            "支持多文件上传",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            help="建议上传Python官方文档、Python核心编程等PDF"
        )

        # 处理按钮
        if st.button("处理文档"):
            # 如果界面中未输入API Key，但环境变量中有，则使用环境变量中的
            if default_api_key:
                qwen_api_key = default_api_key

            if not qwen_api_key:
                st.error("请输入模型API Key")
            elif not pdf_files:
                st.error("请上传PDF文档")
            else:
                with st.spinner("正在处理文档，请稍候..."):
                    try:
                        # 加载文档
                        doc_count = st.session_state.rag_assistant.load_documents(pdf_files)

                        # 创建向量存储
                        st.session_state.rag_assistant.create_vector_store()



                        st.success(f"成功处理了 {doc_count} 个文档，可以开始提问了！")
                        st.session_state.ready = True
                    except Exception as e:
                        st.error(f"处理文档失败: {str(e)}")

    # 主界面 - 提问区域
    st.subheader("请输入您的问题")

    # 示例问题提示
    with st.expander("💡 查看示例问题"):
        st.markdown("- Python 装饰器怎么用？")
        st.markdown("- 列表推导式和生成器表达式的区别是什么？")
        st.markdown("- 什么是闭包？请举个例子说明")
        st.markdown("- 如何高效处理大型文件？")
        st.markdown("- Python中的GIL是什么？它有什么影响？")

    # 问题输入框
    question = st.text_input(
        "请输入问题",  # <-- 修改这里：给一个实际的标签名（对SEO和可访问性有好处）
        placeholder="例如：Python装饰器怎么用？",
        label_visibility="collapsed"  # <-- 添加这一行：在界面上隐藏标签，只保留输入框
    )

    # 提问按钮
    if st.button("获取答案"):
        if not question:
            st.error("请输入您的问题")
        else:
            with st.spinner("正在生成答案，请稍候..."):
                try:
                    answer = st.session_state.rag_assistant.get_answer(question)

                    # 显示答案
                    st.markdown("### 📝 答案")
                    st.markdown(answer)

                except Exception as e:
                    st.error(f"获取答案失败: {str(e)}")

    # 页脚信息
    st.markdown("\n")
    st.markdown("---")
    st.markdown("📚 Python语法专属RAG助手 | 答案基于您上传的PDF文档")


if __name__ == "__main__":
    create_streamlit_app()