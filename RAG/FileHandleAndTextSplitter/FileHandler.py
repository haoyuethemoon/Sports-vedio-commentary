import os
import PyPDF2
import tempfile
import logging

from typing import List, Dict


class FileLoader:
    '''
    处理从前端得到的文件，将文件格式、文件名、文件内容整合到一起
    '''
    def __init__(self,logger=None):
        self.documents = []
        self.logger = logger
        if self.logger == None:
            # 配置日志
            logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
            logger = logging.getLogger(__name__)

    #处理传入的所有文件
    def load_files(self, files) -> List[Dict[str, str]]:
        '''
        :param files:
        :return: 返回以{title:file_name(str), content:file_content(str), type: file_type(str)}为单位的列表，每个dic代表一个文件
        '''
        pdf = []
        txt = []
        md = []
        #pdf、txt文件分开处理
        for file in files:
            name = file.name
            expand = os.path.splitext(name)[-1].lower()
            if expand == ".txt":
                txt.append(file)
            elif expand == ".pdf":
                pdf.append(file)
            elif expand == ".md":
                md.append(file)

        pdf_doc = self.load_pdf_files(pdf)
        txt_doc = self.load_txt_files(txt)
        md_doc = self.load_md_files(md)
        self.documents += pdf_doc
        self.documents += txt_doc
        self.documents += md_doc
        return self.documents

    #处理pdf文件
    def load_pdf_files(self, pdf_files):
        pdf_doc = []
        for pdf_file in pdf_files:
            try:
                # 创建临时文件
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                    tmp_file.write(pdf_file.read())
                    tmp_file_path = tmp_file.name

                # 读取PDF内容
                pdf_reader = PyPDF2.PdfReader(tmp_file_path)
                text = ""
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    extracted_text = page.extract_text()
                    if extracted_text:  # 只添加非空文本
                        text += extracted_text + "\n"

                # 清理临时文件
                os.unlink(tmp_file_path)

                if text:  # 只添加有内容的文档
                    pdf_doc.append({"title":pdf_file.name, "content":text, "type": "pdf"})
                    self.logger.info(f"成功加载PDF文档: {pdf_file.name}，提取到{len(text)}个字符")
                else:
                    self.logger.warning(f"PDF文档{pdf_file.name}中未提取到文本内容")

            except Exception as e:
                self.logger.error(f"加载PDF文档失败 {pdf_file.name}: {str(e)}")
                raise
        return pdf_doc

    #处理txt文件
    def load_txt_files(self, txt_files):
        txt_doc = []
        for txt_file in txt_files:
            try:
                file_content = txt_file.getvalue()
                txt_content = file_content.decode("utf-8")

                if txt_content:
                    txt_doc.append({"title":txt_file.name, "content":txt_content, "type": "txt"})
                    self.logger.info(f"成功加载txt文档: {txt_file.name}，提取到{len(txt_content)}个字符")
                else:
                    self.logger.warning(f"未从txt文档{txt_file.name}中提取到内容")
            except Exception as e:
                self.logger.error(f"加载txt文档失败{txt_file.name}: {str(e)}")
        return txt_doc

    def load_md_files(self, md_files):
        md_doc = []
        for md_file in md_files:
            try:
                file_content = md_file.getvalue()
                txt_content = file_content.decode("utf-8")

                if txt_content:
                    md_doc.append({"title": md_file.name, "content": txt_content, "type": "md"})
                    self.logger.info(f"成功加载md文档: {md_file.name}，提取到{len(txt_content)}个字符")
                else:
                    self.logger.warning(f"未从md文档{md_file.name}中提取到内容")
            except Exception as e:
                self.logger.error(f"加载md文档失败{md_file.name}: {str(e)}")
        return md_doc