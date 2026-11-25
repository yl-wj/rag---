"""PDF -> page evidence -> source-scoped graph -> one atomic vector-index update."""

import hashlib
import json
from pathlib import Path
import re
import shutil

import pymupdf

from .knowledge import build_knowledge
from .store import ScienceStore, dumps, utc_now
from .text import clean_page, index_tokens, split_page
from .config import PROJECT_ROOT
from .acquire import source_path

# SECTION — 匹配常见固定章节名（中英文、不区分大小写）
#能匹配的行示例：2.1 Preparation of SMP-CNT Composite、3.2 Sensing Performance (Strain/Pulse)·
SECTION = re.compile(r"^(?:\d+(?:\.\d+)*[. ]+)?(abstract|introduction|results(?: and analysis)?|discussion|conclusion|methods|references|acknowledg\w*|材料与方法|摘要|结论|参考文献)$", re.I)
# NUMBERED_SECTION — 匹配带编号的自定义英文小节标题（区分大小写）
#能匹配的行示例：2.1 Preparation of SMP-CNT Composite、3.2 Sensing Performance (Strain/Pulse)
NUMBERED_SECTION = re.compile(r"^\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z][A-Za-z0-9 –—,:/()\-]{6,90}$")


def page_text(page, line_numbered=False):
    blocks = []
    for block in page.get_text("dict")["blocks"]:
        # # 0 = 文本块，1 = 图片块"bbox": [x0, y0, x1, y1],
        if block["type"] != 0:
            continue
        lines = []
        for line in block["lines"]:
            spans = line["spans"]
            text = "".join(span["text"] for span in spans)
            numeric = re.fullmatch(r"\s*\d{1,4}\s*", text)
            #small_margin_number（右侧行号）：数字行 + 起始 x 坐标在页面右侧 80% 以外 + 字号 < 6.5pt → 判定为行号。
            small_margin_number = (line_numbered and numeric and line["bbox"][0] > page.rect.width * .8
                                   and max(span["size"] for span in spans) < 6.5)
            #footer_number（页脚页码）：数字行 + 起始 y 坐标在页面底部 92% 以外 → 判定为页码。
            footer_number = numeric and line["bbox"][1] > page.rect.height * .92
            if not small_margin_number and not footer_number:
                lines.append(text)
        if lines:
            blocks.append("\n".join(lines))
    return clean_page("\n".join(blocks))

#parse_pdf 负责对单个本地 PDF 做合法性与黑名单校验后，用 PyMuPDF 按页提取并清洗文本，
# 切分成带物理页码、章节名、正文/参考文献角色及图表引用标签的证据列表，最终组装并返回 (paper, evidence) 供后续构图和入库。
def parse_pdf(source: Path, settings, title=None, kind="research_paper", source_name=None, metadata=None):
    source = source.expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".pdf":
        raise ValueError(f"PDF 文件不存在或扩展名无效: {source.name}")
    if source.stat().st_size > settings.max_upload_bytes:
        raise ValueError("PDF 超过 30 MB 的初期导入上限")
    if kind not in {"research_paper", "research_plan", "review"}:
        raise ValueError("未知文献类型")
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    references = json.loads((PROJECT_ROOT / "science_agent/design_references.json").read_text(encoding="utf-8"))
    if checksum in {item["sha256"] for item in references["documents"]} or (metadata or {}).get("purpose") == "architecture_reference_only":
        raise ValueError("该文献是用户指定的架构参考论文，不属于检索语料，禁止写入论文知识库")
    paper_id = "P_" + checksum[:12]
    metadata = dict(metadata or {})
    source_name = source_name or source.name
    evidence, empty_pages, section = [], [], "正文"
    with pymupdf.open(source) as document:
        if document.needs_pass:
            raise ValueError("暂不支持加密 PDF，请先解密")
        if len(document) > settings.max_pages:
            raise ValueError(f"PDF 超过初期 {settings.max_pages} 页上限；请在配置中显式调整")
        #判断当前 PDF 是不是“带页边行号的投稿/审稿手稿”（学术投稿版 PDF 经常会在页边印上 1, 2, 3... 的行号，
        # 方便审稿人定位，比如 xxx_Linenumbered.pdf）。
        line_numbered = bool(metadata.get("line_numbered")) or "linenumbered" in source_name.lower()
        paper_title = title or document.metadata.get("title") or Path(source_name).stem
        for page_index, page in enumerate(document):
            text = page_text(page, line_numbered)
            if len(text.strip()) < 30:
                empty_pages.append(page_index + 1)
                continue
                #扫描这一页的每一行，把所有像“章节标题”的行挑出来，记录下 (标题在本页的字符位置, 标题文字)（ingest.py）。
                #假设这一页 text 中，第 0 个字符处有 1. Introduction，第 820 个字符处有 2.1 Material Synthesis，那么算出来的 headings 就是：
                # [
                #     (0, "1. Introduction"),
                #     (820, "2.1 Material Synthesis"),
                # ]
            headings = [(match.start(), match[0].strip()) for match in re.finditer(r"(?m)^.+$", text)
                        if SECTION.fullmatch(match[0].strip()) or NUMBERED_SECTION.fullmatch(match[0].strip())
                        or re.fullmatch(r"\d{2} / .{3,40}", match[0].strip())]
            #它并没有解析图片本身，只是从这一页的纯文本里，把文字中提到的“图号”用正则抠出来做标记：
            figures = list(dict.fromkeys(re.findall(r"(?:Fig(?:ure)?\.?|图)\s*\d+[a-z]?", text, re.I)))[:8]
            #figures = ['Fig. 5f', 'Fig. 18', 'Fig. 19', 'Fig. 5g', 'Fig. 20']
            #这行代码是从页面文本里提取"表格编号引用"（如 Table 1、Table 2a、表 1），去重后最多保留 8 个。
            tables = list(dict.fromkeys(re.findall(r"(?:Table|表)\s*\d+[a-z]?", text, re.I)))[:8]
            #tables  = ['Table 1', 'Table 2', 'Table 3', 'Table 4']
            #拿这个位置 offset 去匹配章节标题
            next_offset = 0
            for content in split_page(text, settings.chunk_size, settings.chunk_overlap):
                #每个content开始的字符位置offset
                offset = text.find(content, next_offset)
                if offset >= 0:
                    next_offset = offset + 1
                chunk_section = section
                for position, heading in headings:
                    if position <= max(0, offset) + 80:
                        chunk_section = heading
                role = "proposal" if kind == "research_plan" else "article"
                if re.search(r"references|参考文献", chunk_section, re.I) or re.search(r"(?im)^(?:\d+\.\s*)?(?:REFERENCES|参考文献)\s*$", content):
                    role = "reference"
                ordinal = len(evidence) + 1
                evidence.append({"id": f"{paper_id}:E{ordinal:04d}", "paper_id": paper_id,
                                 "ordinal": ordinal, "page": page_index + 1, "section": chunk_section,
                                 "content": content, "role": role, "figures": figures, "tables": tables})
            if headings:
                section = headings[-1][1]
        if not evidence:
            raise ValueError("PDF 无可提取文本；本版本不含 OCR，请先用 MinerU/OCR 生成可检索 PDF")
        if len(evidence) > settings.max_chunks_per_paper:
            raise ValueError(f"该论文需要 {len(evidence)} 个切片，超过 {settings.max_chunks_per_paper} 个上限；请调整配置后完整导入")
        metadata.update({"empty_pages": empty_pages, "parser": "pymupdf", "line_numbered": line_numbered,
                         "chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
                         "figure_grounding": "page_text_references_only", "section_detection": "text_heading_heuristic",
                         "source_level": "supplied_document"})
        paper = {"id": paper_id, "sha256": checksum, "source_name": source_name, "title": paper_title,
                 "kind": kind, "page_count": len(document), "metadata": metadata, "imported_at": utc_now()}
    return paper, evidence


class CorpusImporter:
    def __init__(self, store: ScienceStore):
        self.store = store

    def import_documents(self, specs: list[dict], refresh=False):
        prepared = []
        # Parse and validate the entire batch before publishing anything to the store.
        for spec in specs:
            source = Path(spec["path"]).expanduser().resolve()
            paper, evidence = parse_pdf(source, self.store.settings, title=spec.get("title"), kind=spec.get("kind", "research_paper"),
                                        source_name=spec.get("source_name"), metadata=spec.get("metadata"))
            annotations = spec.get("annotations")
            if annotations is None and self.store.settings.extract_on_import and self.store.settings.generation_available:
                from .extraction import extract_trajectories
                #extract_trajectories 的任务是：调用大模型，从一篇新上传的柔性传感论文里自动抽取出
                # 1 条带精确原文锚点的 MS³ 功能路径（输出格式和 annotations.json 一致，
                # 直接喂给 build_knowledge 构图）。
                annotations = extract_trajectories(self.store.settings, paper, evidence)
                paper["metadata"]["knowledge_extraction"] = "llm_source_aligned_not_expert_reviewed"
            elif annotations:
                #有标注
                paper["metadata"]["knowledge_extraction"] = "curated_seed_paths_with_checked_source_anchors"
            else:
                #无标注,且不使用大模型提取功能路径
                paper["metadata"]["knowledge_extraction"] = "vocabulary_mentions_only"
            #把这篇论文的原文切片和路径标注，验证并转换成论文专属的知识图谱三元组 (nodes, edges, paths)，
            # 直接对应数据库的 nodes、edges、trajectories 三张表。
            graph = build_knowledge(paper, evidence, annotations)
            prepared.append((source, paper, evidence, graph))
        reports = []
        with self.store.corpus_lock, self.store.lock, self.store.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            count = connection.execute("SELECT count(*) FROM papers").fetchone()[0]
            existing = {row[0] for row in connection.execute("SELECT id FROM papers")}
            additional = len({paper["id"] for _, paper, _, _ in prepared} - existing)
            if count + additional > self.store.settings.max_papers:
                raise ValueError(f"初期语料库最多 {self.store.settings.max_papers} 篇论文")
            changed = False
            for source, paper, evidence, (nodes, edges, paths) in prepared:
                paper_id = paper["id"]
                if paper_id in existing and not refresh:
                    reports.append({"paper_id": paper_id, "source_name": paper["source_name"], "status": "unchanged"})
                    continue
                if paper_id in existing:
                    connection.execute("DELETE FROM evidence_fts WHERE paper_id=?", (paper_id,))
                    connection.execute("DELETE FROM papers WHERE id=?", (paper_id,))
                connection.execute("INSERT INTO papers VALUES (?,?,?,?,?,?,?,?)", (
                    paper_id, paper["source_name"], paper["title"], paper["kind"], paper["sha256"], paper["page_count"],
                    dumps(paper["metadata"]), paper["imported_at"]))
                connection.executemany("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?,?)", [(
                    e["id"], paper_id, e["ordinal"], e["page"], e["section"], e["content"], e["role"], dumps(e["figures"]), dumps(e["tables"])) for e in evidence])
                connection.executemany("INSERT INTO evidence_fts VALUES (?,?,?)", [
                    (e["id"], paper_id, " ".join(index_tokens(e["content"]))) for e in evidence])
                connection.executemany("INSERT INTO nodes VALUES (?,?,?,?,?,?)", [
                    (n["id"], paper_id, n["label"], n["node_type"], n["concept_key"], dumps(n["properties"])) for n in nodes])
                connection.executemany("INSERT INTO edges VALUES (?,?,?,?,?,?,?,?)", [
                    (e["id"], paper_id, e["source"], e["target"], e["relation"], dumps(e["evidence_ids"]), e["status"], dumps(e["properties"])) for e in edges])
                connection.executemany("INSERT INTO trajectories VALUES (?,?,?,?,?,?,?,?,?,?,?)", [
                    (p["id"], paper_id, p["schema_name"], p["statement"], p["status"], dumps(p["roles"]), dumps(p["node_ids"]),
                     dumps(p["edge_ids"]), dumps(p["evidence_ids"]), dumps(p["gaps"]), dumps(p["conditions"])) for p in paths])
                paper_dir = self.store.settings.data_dir / "papers"
                paper_dir.mkdir(parents=True, exist_ok=True)
                destination = paper_dir / (paper_id + ".pdf")
                if source != destination.resolve():
                    shutil.copyfile(source, destination)
                reports.append({"paper_id": paper_id, "source_name": paper["source_name"], "status": "imported",
                                "evidence": len(evidence), "nodes": len(nodes), "edges": len(edges), "trajectories": len(paths),
                                "empty_pages": paper["metadata"]["empty_pages"]})
                existing.add(paper_id)
                changed = True
            if changed:
                self.store.rebuild_vectors(connection)
        return {"documents": reports, "stats": self.store.stats()}
#manifest实际上指的是corpus.json文件
    #它读取 corpus.json 和配套的 annotations.json，把每篇文档转换成带 path、kind、metadata、annotations 的 spec 列表，
    # 再交给 import_documents 完成真正的解析与入库。
    def import_manifest(self, manifest: Path, source_dir: Path | None = None, refresh=False):
        manifest = manifest.resolve()
        content = json.loads(manifest.read_text(encoding="utf-8"))
        annotations_path = content.get("annotations")
        annotations = json.loads((manifest.parent / annotations_path).read_text(encoding="utf-8")) if annotations_path else {}
        specs = []
        for item in content["documents"]:
            item = dict(item)
            source = source_path(item.pop("source"), self.store.settings, manifest)
            if source_dir:
                source = source_dir / source.name
            elif not source.is_absolute():
                source = manifest.parent / source
            specs.append({**item, "path": source, "annotations": annotations.get(item.get("key"))})
        return self.import_documents(specs, refresh=refresh)
