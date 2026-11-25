"""Download the explicitly listed open-access research corpus; validate actual PDFs."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import unicodedata

import httpx
import pymupdf

from .config import PROJECT_ROOT, Settings
#读取本地或者网络上的论文pdf文件，统计页数和字符数，判断是否符合要求，最终把结果写入acquisition.json文件

def source_path(source, settings, manifest):
    if source.startswith("@data/"):
        return settings.data_dir / source[len("@data/"):]
    path = Path(source).expanduser()
    return path if path.is_absolute() else manifest.parent / path


def download_corpus(settings, manifest=None):
    manifest = (manifest or PROJECT_ROOT / "science_agent/corpus.json").resolve()
    data = json.loads(manifest.read_text(encoding="utf-8"))

    def validate(content, item):
        if not content.startswith(b"%PDF-"):
            raise ValueError("下载结果不是 PDF 全文")
        with pymupdf.open(stream=content, filetype="pdf") as document:
            text = "".join(page.get_text() for page in document)
            compact = "".join(unicodedata.normalize("NFKC", text).casefold().split())
            doi = item["metadata"]["doi"].casefold()
            if doi not in compact:
                raise ValueError("PDF 中未找到清单 DOI，拒绝以错误文献或摘要页代替全文")
            if len(text) < 6000 or len(document) < 3:
                raise ValueError("全文长度不足")
            return {"pages": len(document), "characters": len(text), "sha256": hashlib.sha256(content).hexdigest()}

    def fetch(item):
        target = source_path(item["source"], settings, manifest)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            return {"key": item["key"], "status": "cached", **validate(target.read_bytes(), item)}
        errors = []
        for url in [item["pdf_url"], *item.get("alternate_pdf_urls", [])]:
            try:
                with httpx.Client(follow_redirects=True, timeout=60) as client:
                    response = client.get(url)
                    response.raise_for_status()
                if len(response.content) > settings.max_upload_bytes:
                    raise ValueError("PDF 超过当前导入大小上限")
                checked = validate(response.content, item)
                temporary = target.with_suffix(".pdf.partial")
                temporary.write_bytes(response.content)
                temporary.replace(target)
                return {"key": item["key"], "status": "downloaded", "download_url": url, **checked}
            except (httpx.HTTPError, ValueError, pymupdf.FileDataError) as error:
                errors.append(type(error).__name__)
        return {"key": item["key"], "status": "failed", "errors": errors}

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(fetch, data["documents"]))
    report = {"documents": results, "complete": all(item["status"] != "failed" for item in results)}
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "acquisition.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = download_corpus(Settings.from_env())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["complete"] else 1)
