from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import CharacterTextSplitter
from langchain_text_splitters.base import Language
import re
from typing import List, Dict, Any
from langchain_core.documents import Document

class MyTextSplitter:
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = overlap
        self.embedding = None

    def fixed_length_split(self, text, filename):

        text_splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False
        )

        return text_splitter.create_documents(text, metadatas={"source" : filename})

    def recursive_split(self, text, filename):

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "。", "\n",  "", " "]
        )

        return text_splitter.create_documents(text)

    def markdown_line_split(self, text: str) -> List[str]:
        """将 Markdown 按行分割"""
        return text.splitlines()

    def find_sentence_break(self, text: str, max_pos: int, prefer_pos: int = None) -> int:
        """
        在指定位置附近寻找最近的句子结束符
        返回最佳切割位置
        """
        if prefer_pos is None:
            prefer_pos = max_pos

        # 定义句子结束符
        sentence_endings = r'[.!?。！？…]'
        sentence_end_pattern = re.compile(sentence_endings)

        # 从prefer_pos向前查找最近的句子结束符
        for i in range(min(prefer_pos, len(text)), -1, -1):
            if i <= 0:
                break
            match = sentence_end_pattern.search(text[i - 1:i + 1])
            if match and text[i - 1:i + 1].endswith(match.group()):
                # 确保这不是缩写的一部分（比如Mr. Dr.等）
                prev_word = ""
                j = i - 2
                while j >= 0 and text[j].isalpha():
                    prev_word = text[j] + prev_word
                    j -= 1

                # 检查是否为常见缩写（可根据需要扩展）
                common_abbreviations = {'mr', 'mrs', 'ms', 'dr', 'prof', 'inc', 'ltd', 'co', 'etc', 'vs', 'esp', 'ie',
                                        'eg'}
                if prev_word.lower() not in common_abbreviations:
                    return i

        # 如果没找到句子结束符，尝试找标点符号
        punctuation = r'[,.;:，。；：]'
        punct_pattern = re.compile(punctuation)
        for i in range(min(prefer_pos, len(text)), -1, -1):
            if i <= 0:
                break
            if punct_pattern.search(text[i - 1:i + 1]):
                return i

        # 如果还是找不到，就在max_pos处切割（最坏情况）
        return max_pos

    def preserve_trailing_punctuation(self, original_text: str, chunk_text: str, max_pos: int) -> str:
        """
        如果原文本在max_pos位置后有标点，将其追加到chunk_text后面
        """
        if max_pos < len(original_text):
            # 查找max_pos之后的第一个标点符号
            post_text = original_text[max_pos:]
            # 匹配连续的标点符号
            punct_match = re.match(r'^[.,;:!?。；：！？…\s]+', post_text)
            if punct_match:
                punctuation_part = punct_match.group()
                # 将标点符号添加到chunk的末尾
                return chunk_text + punctuation_part

        return chunk_text

    def split_text_by_sentences(self, text: str, chunk_size: int, overlap: int = 0) -> List[str]:
        """
        将文本按照句子边界分割成块，确保长句子也能被适当处理
        """
        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size

            # 如果剩余文本小于chunk_size，直接添加
            if end >= len(text):
                remaining_text = text[start:]
                if remaining_text.strip():
                    chunks.append(remaining_text)
                break

            # 寻找最佳切割点
            cut_pos = self.find_sentence_break(text, end, end)

            # 如果找到的切割点比开始位置还小（即没找到合适的句子边界）
            # 或者切割点距离开始位置太近（不到一半chunk_size），则使用强制切割
            if cut_pos <= start or (cut_pos - start < chunk_size * 0.5 and end < len(text)):
                # 检查是否当前段落是一个超长句子，如果是，则强制在chunk_size处分割
                if end < len(text):
                    cut_pos = end
                else:
                    cut_pos = len(text)

            chunk = text[start:cut_pos].rstrip()  # 移除右侧空白

            # 重要：保留原文本中cut_pos位置后的标点符号
            if cut_pos < len(text):
                chunk = self.preserve_trailing_punctuation(text, chunk, cut_pos)

            chunks.append(chunk)

            # 计算下一个起始位置（考虑重叠）
            next_start = cut_pos
            if overlap > 0 and cut_pos < len(text):
                # 从当前位置往前找overlap长度的内容作为重叠
                overlap_start = max(start, cut_pos - overlap)
                next_start = overlap_start

            start = next_start

            # 防止无限循环
            if start <= cut_pos and cut_pos < len(text):
                # 如果无法前进，至少前进一个字符
                if start == next_start:
                    start = cut_pos + 1

        # 过滤空chunk
        return [chunk for chunk in chunks if chunk.strip()]

    def split_long_sentence(self, text: str, chunk_size: int, overlap: int = 0) -> List[str]:
        """
        专门处理超长句子的分块，确保句末标点保留
        """
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size

            # 如果剩余部分小于chunk_size，直接添加
            if end >= len(text):
                chunk = text[start:].rstrip()
                if chunk.strip():
                    # 保留原始结尾的标点
                    remaining_post = text[len(text):]  # 这里不会有额外内容，所以保持不变
                    chunks.append(chunk)
                break

            # 找到end位置前最近的空格或其他分隔符
            cut_pos = end
            found_separator = False
            for i in range(end, start, -1):
                if text[i - 1] in [' ', ',', ';', '，', '；']:
                    cut_pos = i
                    found_separator = True
                    break

            # 如果没找到分隔符，就按固定长度切割
            if not found_separator:
                cut_pos = end

            chunk = text[start:cut_pos].rstrip()

            # 保留原文本中cut_pos位置后的标点符号
            if cut_pos < len(text):
                chunk = self.preserve_trailing_punctuation(text, chunk, cut_pos)

            chunks.append(chunk)
            start = cut_pos

            # 防止无限循环
            if start == cut_pos:
                start += 1

        return chunks

    def split_markdown_with_headings(
            self,
            markdown_text: str,
            filename: str,
            chunk_size: int = 500,
            chunk_overlap: int = 50
    ) -> List[Document]:
        """
        将 Markdown 文本按段落切分，并为每个 chunk 添加所在标题路径和文件名。
        改进：在句子边界处进行切割，避免破坏句子完整性，同时处理超长句子。
        """
        # 正则匹配标题行：# Title 或 ## Title 等
        heading_pattern = re.compile(r'^(#{1,6})\s+(.*)', re.MULTILINE)

        lines = self.markdown_line_split(markdown_text)
        documents = []

        # 当前标题栈：索引 0 是 H1，1 是 H2，... 最多到 H6
        current_headings = [""] * 6  # 初始化为空字符串

        # 使用变量来保存累积的内容，替代原来的类属性方式
        pending_content = ""

        for idx, line in enumerate(lines):
            heading_match = heading_pattern.match(line)
            if heading_match:
                # 遇到新标题时，先处理之前的累积内容
                if pending_content.strip():
                    # 先按句子边界分割
                    chunks = self.split_text_by_sentences(pending_content, chunk_size, chunk_overlap)

                    # 检查每个chunk，如果某个chunk仍然很长，可能是超长句子，需要进一步处理
                    refined_chunks = []
                    for chunk in chunks:
                        if len(chunk) > chunk_size:
                            # 这可能是一个超长句子，使用专门的方法处理
                            sub_chunks = self.split_long_sentence(chunk, chunk_size, chunk_overlap)
                            refined_chunks.extend(sub_chunks)
                        else:
                            refined_chunks.append(chunk)

                    headings_path = [h for h in current_headings if h]
                    for chunk in refined_chunks:
                        if chunk.strip():  # 只添加非空chunk
                            doc = Document(
                                page_content=chunk,
                                metadata={
                                    "headings": headings_path.copy(),
                                    "source": filename
                                }
                            )
                            documents.append(doc)

                # 清空累积内容
                pending_content = ""

                # 更新标题
                hashes, title = heading_match.groups()
                level = len(hashes)  # 1 到 6
                for i in range(level - 1, 6):
                    if i == level - 1:
                        current_headings[i] = title.strip()
                    else:
                        current_headings[i] = ""
            else:
                # 累积内容直到遇到新标题或处理完所有行
                if pending_content:
                    pending_content += '\n' + line
                else:
                    pending_content = line

        # 处理最后剩余的内容
        if pending_content.strip():
            # 先按句子边界分割
            chunks = self.split_text_by_sentences(pending_content, chunk_size, chunk_overlap)

            # 检查每个chunk，如果某个chunk仍然很长，可能是超长句子，需要进一步处理
            refined_chunks = []
            for chunk in chunks:
                if len(chunk) > chunk_size:
                    # 这可能是一个超长句子，使用专门的方法处理
                    sub_chunks = self.split_long_sentence(chunk, chunk_size, chunk_overlap)
                    refined_chunks.extend(sub_chunks)
                else:
                    refined_chunks.append(chunk)

            headings_path = [h for h in current_headings if h]
            for chunk in refined_chunks:
                if chunk.strip():  # 只添加非空chunk
                    doc = Document(
                        page_content=chunk,
                        metadata={
                            "headings": headings_path.copy(),
                            "source": filename
                        }
                    )
                    documents.append(doc)

        # for doc in documents:
        #     # 初始化一个用于存放元数据的字符串
        #     metadata_str = ""
        #     # 遍历元数据字典
        #     for key, value in doc.metadata.items():
        #         # 将 key 和 value 转换为字符串并拼接
        #         # 注意处理 value 可能是列表、字典等情况，str() 通常能处理
        #         metadata_str += f"{key}: {value} "
        #
        #         # 将元数据字符串和原始内容拼接
        #     # 可以选择放在前面、后面或中间
        #     enhanced_content = metadata_str + "\n\n" + doc.page_content
        #
        #     # 更新文档的 page_content
        #     doc.page_content = enhanced_content
        return documents