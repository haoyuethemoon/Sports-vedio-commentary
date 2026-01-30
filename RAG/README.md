## 使用说明
在.env文件中配置api_key和llm_model_name，默认使用阿里云旗下模型
先启动docker和qdrant向量数据库，默认使用url访问Qdrant数据库
```commandline
docker run --rm -it -p 6333:6333 -p 6334:6334 -v qdrant-storage:/qdrant/storage qdrant/qdrant:v1.15.3
```
terminal中确保工作目录在RAG，然后运行
```commandline
streamlit run main.py
```
