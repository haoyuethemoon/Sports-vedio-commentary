import requests
from bs4 import BeautifulSoup
from bs4.element import Tag
import re
import time
from urllib.parse import unquote


def get_baike_structured_md(url: str) -> str:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Referer": "https://baike.baidu.com/",
    }

    try:
        time.sleep(1.5)
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        response.encoding = response.apparent_encoding
        soup = BeautifulSoup(response.text, "html.parser")

        # 1. 清理干扰
        for tag in soup.find_all(["table", "caption", "img", "video", "script", "style", "iframe"]):
            tag.decompose()
        for tag in soup.find_all(class_=re.compile(r"reference|note|fnote|sup|edit-icon")):
            tag.decompose()
        for tag in soup.find_all(class_=re.compile(r"lemma-sidebar|side-box|recommend-box|float-content|bottom-recommend")):
            tag.decompose()

        # 2. 定位正文
        main_content = soup.find(id="main-content") or soup.find(class_="main-content") or soup
        if not main_content:
            return "未找到正文区域，可能页面结构已变更"

        candidates = main_content.find_all(
            lambda tag: isinstance(tag, Tag) and
                        (tag.name in {"h2", "h3", "div", "li"})
        )

        # 3. 生成 Markdown
        md_blocks = []

        # 主标题
        page_title = soup.find(class_="lemma-title")
        if page_title:
            main_title = page_title.get_text(strip=True).replace("\n", "")
            if main_title:
                md_blocks.append(f"# {main_title}\n\n")

        # 摘要
        summary = soup.find(class_=re.compile(r"lemma-summary|lemmaWgt-lemmaSummary"))
        if summary:
            txt = re.sub(r"\[\s*\d+(?:-\d+)?\s*\]", "", summary.get_text(strip=True))
            summary_txt = re.sub(r"\s+", " ", txt)
            if summary_txt:
                md_blocks.append(f"> 摘要：{summary_txt}\n\n")

        # 遍历候选节点
        for elem in candidates:
            # —— 标题 ——
            if (elem.name in {"h2", "h3"}) or \
               (elem.name == "div" and set(elem.get("class", [])) & {"level-2", "level-3"}):
                txt = elem.get_text(strip=True)
                if not txt or re.match(r"表\d+|表格|参考资料", txt):
                    continue
                prefix = "##" if (elem.name == "h2" or "level-2" in elem.get("class", [])) else "###"
                md_blocks.append(f"\n{prefix} {txt}\n")
                continue

            # —— 列表项 ——
            if elem.name == "li":
                parent = elem.parent
                marker = "-" if parent and parent.name == "ul" else "1."
                txt = re.sub(r"\[\s*\d+(?:-\d+)?\s*\]", "", elem.get_text(strip=True))
                clean_txt = re.sub(r"\s+", " ", txt)
                md_blocks.append(f"  {marker} {clean_txt}\n")
                continue

            # —— 普通段落 ——
            if elem.name == "div" and (re.search(r"para|lemma-p", " ".join(elem.get("class", [])))):
                txt = re.sub(r"\[\s*\d+(?:-\d+)?\s*\]", "", elem.get_text(strip=True))
                txt = re.sub(r"\(注：.*?\)", "", txt)
                txt = re.sub(r"\s+", " ", txt).strip()
                # 去掉垃圾整行
                if re.fullmatch(r".*(原标题|标题|播报|编辑)\s*[:：\-]?\s*(原标题|标题|播报|编辑).*", txt):
                    continue
                if txt:
                    md_blocks.append(f"{txt}\n")

        # 4. 后处理
        md_content = "".join(md_blocks)
        md_content = re.sub(r"##\n+", "##\n\n", md_content)
        md_content = re.sub(r"###\n+", "###\n\n", md_content)
        md_content = re.sub(r"\n{3,}", "\n\n", md_content)
        md_content = re.sub(
            r"[^\u4e00-\u9fa5a-zA-Z0-9.,;!?\n #。！？；：“”‘’（）《》【】、\-*]",
            "",
            md_content,
        )

        # ① 先在最开头插入二级标题“简介”
        md_content = "## 简介\n\n" + md_content.lstrip()

        # ② 再整段删除目录（目录标题 + 它的所有列表）
        md_content = re.sub(r'(?s)\n##\s+目录\s*\n(.*?)(?=\n##)', '', md_content)
        #md_content = re.sub(r'(?s)\n##\s+生涯数据\s*\n.*?(?=\n##|\Z)', '', md_content)

        return md_content.strip()

    except requests.exceptions.HTTPError as e:
        return f"URL错误：{str(e)}"
    except requests.exceptions.Timeout:
        return "请求超时，请重试"
    except Exception as e:
        return f"处理失败：{str(e)}"


if __name__ == "__main__":
    target_url = ["https://baike.baidu.com/item/%E5%95%86%E7%AB%A3%E7%A8%8B?fromModule=lemma_search-box",
                  "https://baike.baidu.com/item/%E7%8E%8B%E6%9B%A6%E9%9B%A8?fromModule=lemma_search-box",
                  "https://baike.baidu.com/item/%E7%8E%8B%E6%AC%A3%E7%91%9C/20179547",
                  "https://baike.baidu.com/item/%E7%8E%8B%E9%9B%85%E7%B9%81?fromModule=lemma_search-box",
                  "https://baike.baidu.com/item/%E5%90%B4%E6%98%93%E6%98%BA?fromModule=lemma_search-box",
                  "https://baike.baidu.com/item/%E8%A2%81%E6%82%A6/15847370?fromModule=search-result_lemma",
                  "https://baike.baidu.com/item/%E5%BC%A0%E5%B8%85/15125",
                  "https://baike.baidu.com/item/%E5%BC%A0%E4%B9%8B%E8%87%BB?fromModule=lemma_search-box",
                  "https://baike.baidu.com/item/%E9%83%91%E9%92%A6%E6%96%87/7679103",
                  "https://baike.baidu.com/item/%E6%9C%B1%E7%90%B3/1602671?fromModule=lemma_search-box"]
    for url in target_url:
        md_content = get_baike_structured_md(url)

        if md_content.startswith(("URL错误", "请求超时", "处理失败", "未找到")):
            print(md_content)
        else:
            keyword = unquote(url.split("/")[-1].split("?")[0])
            filename = f"{keyword}_百度百科.md"
            with open(filename, "w", encoding="utf-8") as f:
                f.write(md_content)
            print(f"已生成结构化 Markdown 文件：{filename}")
            # print("\n结构预览：")
            # for line in md_content.split("\n")[:30]:
            #     print(line)