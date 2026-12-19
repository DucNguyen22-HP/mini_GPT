from html import unescape
import json
import re
import unicodedata
from urllib.parse import urlparse

from bs4 import BeautifulSoup



GDL_RIGHTS = "https://creativecommons.org/licenses/by/4.0/"
DIALOGUE = re.compile(r'(?m)^\s*[-–—]\s*(?=[^\W\d_])|“[^”\n]{3,}”|"[^"\n]{3,}"')
GDL_END = re.compile(
    r'you are free to download|original story|brought to you by|creative commons|all rights reserved|'
    r'cc[\s–-]*by\b|^©|copyright|^\s*cảm ơn bạn đã đọc|^\s*cuốn sách này được', re.I
)
GDL_RESTRICTED = re.compile(r'cc[\s–-]*by[\s–-]*(?:nc|nd|sa)\b|creativecommons\.org/licenses/by-(?:nc|nd|sa)|'
                            r'attribution[\s–-]*(?:noncommercial|no[ -]?derivatives|sharealike)|all rights reserved', re.I)


def slug(url):
    return urlparse(url).path.rstrip("/").split("/")[-1]


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold()))


def flatten(fragment):
    soup = BeautifulSoup(unescape(fragment), "html.parser")
    for node in soup.find_all("br"):
        node.replace_with("\n")
    for node in soup.select("p,div"):
        node.append("\n")
    text = unicodedata.normalize("NFC", soup.get_text()).replace("\xad", "").replace("\u200b", "")
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def gdl_catalogue(catalogue):
    links = set()
    for name in ("gdl_three", "gdl_four", "gdl_content_four"):
        soup = BeautifulSoup((catalogue / name).read_bytes(), "html.parser", from_encoding="utf-8")
        links.update(slug(a["href"]) for a in soup.select("a[href*='/book/']"))
    return links


def parent_titles(cache):
    parent = cache / "package"
    titles = set()
    for name in ("prior_clean_sources.jsonl", "added_sources.jsonl"):
        for line in (parent / name).read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry.get("work"):
                titles.add(normalized(entry["work"]))
    return titles


def gdl_candidates(catalogue, cache, audit, rejected):
    metadata = {r["postId"]: r for r in json.loads((cache / "probe_gdl_meta").read_bytes())["books"]}
    body = json.loads((cache / "probe_gdl_body").read_bytes())["data"]
    supported_levels = gdl_catalogue(catalogue)
    duplicate_titles = parent_titles(cache)
    for book in body:
        meta = metadata.get(book["bookId"])
        if not meta or not book["chapters"]:
            continue
        title = flatten(book["title"])
        contributors = book["contributors"] or []
        names = [c.get("name", "").strip() for c in contributors
                 if c.get("type", "").strip().casefold() == "author"]
        row = {"source": "Global Digital Library", "work": title, "publisher": flatten(book["publisher"] or ""),
               "author": ", ".join(n for n in names if n), "source_url": meta["postLink"],
               "rights_url": GDL_RIGHTS, "license": "CC BY 4.0",
               "catalogue_level_3_or_4": meta["post_name"] in supported_levels, "contributors": contributors}
        audit["gdl_book_with_text"] += 1
        if normalized(title) in duplicate_titles:
            rejected.append({**row, "reason": "title in XL140 manifest"})
            continue
        if {r["slug"] for r in meta["license"]} != {"cc-by-4-0"}:
            rejected.append({**row, "reason": "book metadata does not state CC BY 4.0"})
            continue
        pages = ["\n".join(flatten(item["content"]) for item in chapter if item["type"] == "text").strip()
                 for chapter in book["chapters"]]
        pages = [page for page in pages if page]
        if any(GDL_RESTRICTED.search(page) for page in pages):
            rejected.append({**row, "reason": "conflicting or restrictive book credits"})
            continue
        if len(pages) < 3 or not row["author"] or not row["publisher"]:
            rejected.append({**row, "reason": "insufficient text or attribution"})
            continue
        first = pages[0]
        if (book.get("hasCoverPage") or normalized(first).startswith(normalized(title))
                or re.search(r'nhà xuất bản|bản dịch được đóng góp|^tác giả|^dịch giả', first, re.I | re.M)):
            pages = pages[1:]
        else:
            first = ""
        narrative = []
        for page in pages:
            if GDL_END.search(page):
                break
            narrative.append(page)
        text = "\n\n".join(narrative)
        if len(text) < 280 or len(DIALOGUE.findall(text)) < 2:
            rejected.append({**row, "reason": "insufficient prose or dialogue"})
            continue
        credits = [first, *[page for page in pages if GDL_END.search(page)]]
        yield {**row, "work_id": "gdl:" + meta["post_name"], "modern": True,
               "genre": "truyện thiếu nhi", "text": text,
               "source_credits": [credit for credit in credits if credit]}
