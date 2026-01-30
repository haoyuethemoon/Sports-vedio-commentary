import requests
from bs4 import BeautifulSoup
import re
from urllib.parse import quote
import time


def get_baike_content(url):

    #模拟正常浏览器访问
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Referer": "https://baike.baidu.com/",
        "Connection": "keep-alive"
    }

    try:
        time.sleep(1 + float(time.time() % 2))  # 随机延迟1-3秒
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        response.encoding = response.apparent_encoding

        soup = BeautifulSoup(response.text, "html.parser")

        # 移除所有表格标签（包括基本信息栏、正文内表格）
        # 百度百科的表格通常用<table>标签，直接删除所有<table>元素
        for table in soup.find_all('table'):
            table.decompose()  # 从HTML树中彻底移除表格

        # 提取摘要和正文（此时已不含表格内容）
        summary = soup.find(class_=re.compile(r"lemma-summary|lemmaWgt-lemmaSummary"))
        paragraphs = soup.find_all("div", class_=re.compile(r"para|lemma-p"))

        all_text = []
        if summary:
            all_text.append(summary.get_text(strip=True))
        for para in paragraphs:
            para_text = para.get_text(strip=True)
            if para_text:
                all_text.append(para_text)

        if not all_text:
            if "验证" in response.text or "请登录" in response.text:
                return "请求被拦截（需验证），请稍后重试或手动访问页面。"
            else:
                return "未找到词条内容，请检查词条名称是否正确。"

        # 合并文本并处理换行
        content = "\n\n".join(all_text)
        content = re.sub(r"\n{3,}", "\n\n", content)

        # 去除所有引用标记（单个数字/数字范围）
        content = re.sub(
            r"\[\s*(\d+\s*-\s*\d+|\d+)\s*\]",
            "",
            content
        )

        # 清理多余空格
        content = re.sub(r" +", " ", content)
        content = re.sub(r"\n +", "\n", content)

        # 保留常用标点，过滤特殊符号
        content = re.sub(
            r"[^\u4e00-\u9fa5a-zA-Z0-9.,;!?\n ，。！？；：“”‘’（）《》【】、]",
            "",
            content
        )

        return content.strip()

    except requests.exceptions.HTTPError as e:
        return f"页面不存在（404），错误：{e}"
    except requests.exceptions.Timeout:
        return "请求超时，请重试。"
    except Exception as e:
        return f"爬取失败：{str(e)}"


if __name__ == "__main__":
    keyword = "吴易昺"  # 可替换为含表格的词条（如"计算机"）
    encoded_keyword = quote(keyword, encoding='utf-8')
    url = f"https://baike.baidu.com/item/{encoded_keyword}"
    content = get_baike_content(url)
    print(f"【{keyword}】百度百科内容（已去除表格和引用标记）：\n")
    print(content)

    with open(f"{keyword}_百度百科.txt", "w", encoding="utf-8") as f:
        f.write(content)
    print(f"\n内容已保存至 {keyword}_百度百科.txt")