"""PDF -> page evidence -> source-scoped graph -> one atomic vector-index update."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

import pymupdf

from .knowledge import build_knowledge, build_mars_mm_knowledge
from .store import ScienceStore, dumps, utc_now
from .text import clean_page, index_tokens, split_page
from .config import PROJECT_ROOT
from .acquire import source_path

DOMAIN_NAMES_ZH = {
    "electrochemical_storage": "电化学储能",
    "catalysis_conversion": "催化与转化",
    "photovoltaic_optoelectronic": "光伏与光电子",
    "separation_transport": "分离与传输",
    "sensing_bioelectronics": "传感与生物电子",
    "actuation_adaptive": "驱动与自适应",
    "biomedical_functional_materials": "生物医用功能材料",
    "energy_harvesting": "能量收集",
    "thermal_management": "热管理",
    "tunable_functional_materials": "可调功能材料",
    "structural_functional_materials": "结构功能材料",
    "protective_surface_materials": "防护表面材料",
    "flexible_electronic_materials": "柔性电子材料",
}

# SECTION — 匹配常见固定章节名（中英文、不区分大小写）
#能匹配的行示例：2.1 Preparation of SMP-CNT Composite、3.2 Sensing Performance (Strain/Pulse)·
SECTION = re.compile(r"^(?:\d+(?:\.\d+)*[. ]+)?(abstract|introduction|results(?: and analysis)?|discussion|conclusion|methods|references|acknowledg\w*|材料与方法|摘要|结论|参考文献)$", re.I)
# NUMBERED_SECTION — 匹配带编号的自定义英文小节标题（区分大小写）
#能匹配的行示例：2.1 Preparation of SMP-CNT Composite、3.2 Sensing Performance (Strain/Pulse)
NUMBERED_SECTION = re.compile(r"^\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z][A-Za-z0-9 –—,:/()\-]{6,90}$")
TABLE_MENTION_RE = re.compile(r"\btab(?:le|\.)?\s*(\d+)\b", re.IGNORECASE)


def _strip_xml_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _clean_xml_text(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.replace("\xa0", " ").replace("\u2009", " ")).strip()


def extract_xml_tables(xml_path: Path, max_rows: int = 20, max_cols: int = 10) -> list[dict]:
    """Extract lossless structured <table-wrap> tables from MARS-MM XML sources."""
    if not xml_path.is_file():
        return []
    try:
        root = ET.fromstring(xml_path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return []

    tables = []
    for el in root.iter():
        if _strip_xml_ns(el.tag) != "table-wrap":
            continue
        label = ""
        caption = ""
        header_rows: list[list[str]] = []
        body_rows: list[list[str]] = []
        for child in el:
            cname = _strip_xml_ns(child.tag)
            if cname == "label":
                label = _clean_xml_text("".join(child.itertext()))
            elif cname == "caption":
                caption = _clean_xml_text("".join(child.itertext()))
        for sub in el.iter():
            sname = _strip_xml_ns(sub.tag)
            if sname == "thead":
                for tr in sub:
                    if _strip_xml_ns(tr.tag) == "tr":
                        cells = [_clean_xml_text("".join(c.itertext())) for c in tr]
                        if any(cells):
                            header_rows.append(cells)
            elif sname == "tbody":
                for tr in sub:
                    if _strip_xml_ns(tr.tag) == "tr":
                        cells = [_clean_xml_text("".join(c.itertext())) for c in tr]
                        if any(cells):
                            body_rows.append(cells)
        if not header_rows and not body_rows:
            all_rows = []
            for sub in el.iter():
                if _strip_xml_ns(sub.tag) == "tr":
                    cells = [_clean_xml_text("".join(c.itertext())) for c in sub]
                    if any(cells):
                        all_rows.append(cells)
            if len(all_rows) >= 2:
                header_rows = [all_rows[0]]
                body_rows = all_rows[1:]
        if not header_rows or not body_rows:
            continue
        headers = header_rows[-1][:max_cols]
        ncols = len(headers)
        if ncols < 2:
            continue
        norm_rows = []
        for row in body_rows[:max_rows]:
            if len(row) >= ncols:
                norm_rows.append(row[:ncols])
            else:
                norm_rows.append(row + [""] * (ncols - len(row)))
        if not norm_rows:
            continue
        tbl_label = label or f"Table {len(tables) + 1}"
        md_lines = [
            "| " + " | ".join((h or "-").replace("|", "/") for h in headers) + " |",
            "| " + " | ".join(["---"] * ncols) + " |",
        ]
        for row in norm_rows[:12]:
            md_lines.append("| " + " | ".join((c or "-").replace("|", "/") for c in row) + " |")
        markdown = "\n".join(md_lines)
        tables.append({
            "label": tbl_label,
            "caption": caption[:600],
            "headers": headers,
            "rows": norm_rows,
            "table_markdown": markdown,
            "sha256": hashlib.sha256(f"{tbl_label}\n{caption}\n{markdown}".encode("utf-8")).hexdigest(),
        })
    return tables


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


def extract_pdf_assets(source: Path, paper_id: str, settings, evidence: list[dict]):
    """Lightweight PyMuPDF image extractor for manually uploaded PDFs."""
    asset_dir = settings.data_dir / "assets" / paper_id
    assets, links, seen_hashes = [], [], set()
    fig_counter = 0
    try:
        with pymupdf.open(source) as document:
            for page_index, page in enumerate(document):
                page_no = page_index + 1
                page_ev = [e for e in evidence if e["page"] == page_no and e["role"] != "reference"]
                for img_info in page.get_images(full=True)[:6]:
                    xref = img_info[0]
                    try:
                        extracted = document.extract_image(xref)
                    except Exception:
                        continue
                    if not extracted:
                        continue
                    width, height = extracted.get("width", 0), extracted.get("height", 0)
                    img_bytes = extracted.get("image", b"")
                    if width < 140 or height < 140 or len(img_bytes) < 4096:
                        continue
                    digest = hashlib.sha256(img_bytes).hexdigest()
                    if digest in seen_hashes:
                        continue
                    seen_hashes.add(digest)
                    fig_counter += 1
                    ext = (extracted.get("ext") or "png").lower()
                    if ext not in {"png", "jpg", "jpeg", "webp"}:
                        ext = "png"
                    asset_dir.mkdir(parents=True, exist_ok=True)
                    filename = f"fig_{fig_counter:02d}_p{page_no:03d}.{ext}"
                    target = asset_dir / filename
                    target.write_bytes(img_bytes)
                    rel_path = f"assets/{paper_id}/{filename}"
                    label = f"Fig. (p.{page_no} #{fig_counter})"
                    caption = ""
                    if page_ev:
                        if page_ev[0].get("figures"):
                            label = page_ev[0]["figures"][0]
                        cap_match = re.search(r"(?:Fig(?:ure)?\.?\s*\d+[a-z]?[^\n]{5,240})", page_ev[0]["content"], re.I)
                        caption = cap_match.group(0).strip() if cap_match else f"第 {page_no} 页提取图像"
                    asset_id = f"{paper_id}:FIG_{fig_counter:02d}"
                    assets.append({
                        "id": asset_id, "paper_id": paper_id, "kind": "figure", "label": label,
                        "page": page_no, "caption": caption, "image_path": rel_path,
                        "image_function": "pdf_embedded_figure", "contains_microscopy": False,
                        "vlm_summary": "", "metadata": {"width": width, "height": height, "source": "pymupdf"},
                        "sha256": digest,
                    })
                    for ev in page_ev:
                        rel_type = "explicit_mention" if label in ev.get("figures", []) else "same_page"
                        links.append((ev["id"], asset_id, rel_type))
                    if fig_counter >= 16:
                        break
                if fig_counter >= 16:
                    break
    except Exception:
        return [], []
    return assets, links


class CorpusImporter:
    def __init__(self, store: ScienceStore):
        self.store = store

    def _insert_assets(self, connection, assets, asset_links):
        if assets:
            connection.executemany(
                "INSERT INTO paper_assets VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [(a["id"], a["paper_id"], a["kind"], a["label"], a["page"], a["caption"], a["image_path"],
                  a["image_function"], 1 if a.get("contains_microscopy") else 0, a.get("vlm_summary", ""),
                  dumps(a.get("metadata", {})), a.get("sha256", "")) for a in assets],
            )
        if asset_links:
            unique_links = list(dict.fromkeys(asset_links))
            connection.executemany(
                "INSERT INTO evidence_assets VALUES (?,?,?)",
                unique_links,
            )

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
                annotations = extract_trajectories(self.store.settings, paper, evidence)
                paper["metadata"]["knowledge_extraction"] = "llm_source_aligned_not_expert_reviewed"
            elif annotations:
                paper["metadata"]["knowledge_extraction"] = "curated_seed_paths_with_checked_source_anchors"
            else:
                paper["metadata"]["knowledge_extraction"] = "vocabulary_mentions_only"
            graph = build_knowledge(paper, evidence, annotations)
            assets, asset_links = extract_pdf_assets(source, paper["id"], self.store.settings, evidence)
            if assets:
                paper["metadata"]["figure_grounding"] = "pymupdf_extracted_assets"
            prepared.append((source, paper, evidence, graph, assets, asset_links))
        reports = []
        with self.store.corpus_lock, self.store.lock, self.store.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            count = connection.execute("SELECT count(*) FROM papers").fetchone()[0]
            existing = {row[0] for row in connection.execute("SELECT id FROM papers")}
            additional = len({paper["id"] for _, paper, _, _, _, _ in prepared} - existing)
            if count + additional > self.store.settings.max_papers:
                raise ValueError(f"初期语料库最多 {self.store.settings.max_papers} 篇论文")
            changed = False
            for source, paper, evidence, (nodes, edges, paths), assets, asset_links in prepared:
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
                self._insert_assets(connection, assets, asset_links)
                paper_dir = self.store.settings.data_dir / "papers"
                paper_dir.mkdir(parents=True, exist_ok=True)
                destination = paper_dir / (paper_id + ".pdf")
                if source != destination.resolve():
                    shutil.copyfile(source, destination)
                reports.append({"paper_id": paper_id, "source_name": paper["source_name"], "status": "imported",
                                "evidence": len(evidence), "assets": len(assets), "nodes": len(nodes), "edges": len(edges), "trajectories": len(paths),
                                "empty_pages": paper["metadata"]["empty_pages"]})
                existing.add(paper_id)
                changed = True
            if changed:
                self.store.rebuild_vectors(connection)
        return {"documents": reports, "stats": self.store.stats()}

    def import_mars_mm(self, dataset_dir: Path, limit: int | None = None, domain_id: str | None = None, refresh: bool = False, replace_existing: bool = False):
        """Batch-import structured MARS-MM dataset (corpus JSON + figures + benchmark references + PDFs)."""
        import gzip

        root = Path(dataset_dir).expanduser().resolve()
        corpus_dir = root / "corpus/mars_data_v1.8"
        inv_path = corpus_dir / "record_inventory.jsonl"
        if not inv_path.is_file():
            raise FileNotFoundError(f"找不到 MARS-MM 索引文件: {inv_path}")

        inventory = []
        with open(inv_path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if domain_id and row.get("domain_id") != domain_id:
                        continue
                    inventory.append(row)
        if limit:
            inventory = inventory[:limit]
        if not inventory:
            raise ValueError("没有匹配的可导入 MARS-MM 论文记录")

        # Load benchmark references (sample-level conditions) if present.
        refs_by_pid = {}
        ref_path = root / "benchmark/structured_v0.3/private/references.jsonl.gz"
        if ref_path.is_file():
            with gzip.open(ref_path, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        pid = obj.get("paper_id")
                        if pid:
                            refs_by_pid[pid] = obj.get("records") or []

        prepared = []
        for inv_row in inventory:
            pid = inv_row["paper_id"]
            rec_path = corpus_dir / inv_row["relative_path"]
            if not rec_path.is_file():
                continue
            data_json = json.loads(rec_path.read_text(encoding="utf-8"))
            paper_info = data_json.get("paper") or {}
            dom_info = paper_info.get("primary_functional_domain") or {}
            dom_id = dom_info.get("domain_id") or inv_row.get("domain_id") or "general"
            dom_zh = dom_info.get("name_zh") or DOMAIN_NAMES_ZH.get(dom_id, dom_id)
            dom_en = dom_info.get("name_en") or paper_info.get("corpus_domain") or dom_id
            title = (paper_info.get("title") or pid).strip()
            short_name = title if len(title) <= 44 else title[:43].rstrip() + "…"
            pdf_file = root / "sources/pdfs" / f"{pid}.pdf"
            fig_dir = rec_path.parent / "figures"
            manifest_path = fig_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
            inferred_pages = [
                int(m.group(1))
                for ref in (manifest.get("references") or [])
                for asset_rec in (ref.get("assets") or [])
                if (m := re.search(r"_p(\d{3})_", asset_rec.get("file") or ""))
            ]
            page_count = max(inferred_pages) if inferred_pages else 1

            metadata = {
                "doi": paper_info.get("doi") or inv_row.get("doi") or "",
                "journal": paper_info.get("journal") or "",
                "year": paper_info.get("year") or "",
                "domain_id": dom_id,
                "domain_name_zh": dom_zh,
                "domain_name_en": dom_en,
                "short_name": short_name,
                "primary_task": paper_info.get("primary_task") or "",
                "source_dataset": "MARS-MM",
                "knowledge_extraction": "mars_mm_expert_validated_corpus",
                "figure_grounding": "mars_mm_linked_assets",
                "external_pdf_path": str(pdf_file) if pdf_file.is_file() else "",
                "mars_terms": {k: (v.get("paper_terms") or [])[:8] for k, v in (data_json.get("mars") or {}).items() if isinstance(v, dict)},
                "note": f"{dom_zh} · {paper_info.get('journal', '')} ({paper_info.get('year', '')})".strip(" ·()"),
            }
            checksum = inv_row.get("sha256") or hashlib.sha256(rec_path.read_bytes()).hexdigest()
            paper = {
                "id": pid, "sha256": checksum,
                "source_name": pdf_file.name if pdf_file.is_file() else f"{pid}.json",
                "title": title, "kind": "research_paper",
                "page_count": page_count, "metadata": metadata, "imported_at": utc_now(),
            }

            # Build figure/table assets from image_info + figures/manifest.json
            assets_by_img_id = {}
            assets_by_label = {}
            assets = []

            image_info_by_id = {info.get("image_id"): info for info in (data_json.get("image_info") or []) if info.get("image_id")}
            for ref in manifest.get("references") or []:
                img_ids = ref.get("image_ids") or []
                captions = ref.get("captions") or []
                caption = captions[0] if captions else (ref.get("source_caption") or "")
                for asset_idx, asset_rec in enumerate(ref.get("assets") or []):
                    rel_file = asset_rec.get("file")
                    if not rel_file:
                        continue
                    abs_img = (fig_dir / rel_file).resolve()
                    if not abs_img.is_file():
                        continue
                    primary_img_id = img_ids[0] if img_ids else f"FIG_{ref.get('key', len(assets) + 1)}"
                    info = image_info_by_id.get(primary_img_id) or {}
                    label = info.get("figure") or f"Fig. {ref.get('key', len(assets) + 1)}"
                    if asset_idx > 0:
                        label = f"{label} ({asset_idx + 1})"
                    page_match = re.search(r"_p(\d{3})_", rel_file)
                    page_no = int(page_match.group(1)) if page_match else 1
                    funcs = info.get("image_function") or []
                    func_str = ", ".join(str(x) for x in funcs) if isinstance(funcs, list) else str(funcs or "")
                    aid = f"{pid}:{primary_img_id}" if asset_idx == 0 else f"{pid}:{primary_img_id}_{asset_idx}"
                    if any(a["id"] == aid for a in assets):
                        aid = f"{aid}_{len(assets)}"
                    item = {
                        "id": aid, "paper_id": pid, "kind": "figure", "label": label, "page": page_no,
                        "caption": caption or " ".join(info.get("image_caption") or []),
                        "image_path": str(abs_img),
                        "image_function": func_str or "scientific_figure",
                        "contains_microscopy": bool(info.get("contains_microscopy")),
                        "vlm_summary": "",
                        "metadata": {
                            "width": asset_rec.get("width"), "height": asset_rec.get("height"),
                            "source_image_ids": img_ids, "microscopy_panels": info.get("microscopy_panels") or [],
                            "extraction_method": asset_rec.get("extraction_method") or "",
                        },
                        "sha256": asset_rec.get("sha256") or "",
                    }
                    assets.append(item)
                    for iid in img_ids:
                        assets_by_img_id.setdefault(iid, []).append(aid)
                    assets_by_label.setdefault(label.lower(), []).append(aid)

            # Extract lossless XML <table-wrap> structured tables when sources/xml/{pid}.xml exists
            xml_tables = extract_xml_tables(root / "sources/xml" / f"{pid}.xml")
            metadata["xml_table_count"] = len(xml_tables)
            for t_idx, tbl in enumerate(xml_tables, 1):
                aid = f"{pid}:TBL_{t_idx}"
                t_label = tbl["label"]
                assets.append({
                    "id": aid, "paper_id": pid, "kind": "table", "label": t_label, "page": 1,
                    "caption": tbl["caption"] or t_label,
                    "image_path": "",
                    "image_function": "xml_structured_table",
                    "contains_microscopy": False,
                    "vlm_summary": "",
                    "metadata": {
                        "headers": tbl["headers"],
                        "rows": tbl["rows"],
                        "table_markdown": tbl["table_markdown"],
                        "extraction_method": "xml_table_wrap",
                    },
                    "sha256": tbl["sha256"],
                })
                assets_by_label.setdefault(t_label.lower(), []).append(aid)
                tm = TABLE_MENTION_RE.search(t_label)
                if tm:
                    assets_by_label.setdefault(f"table {tm.group(1)}", []).append(aid)
                    assets_by_label.setdefault(f"tab. {tm.group(1)}", []).append(aid)

            # Build evidence rows and evidence_assets links from data.json['evidence']
            evidence = []
            asset_links = []
            for ordinal, ev in enumerate(data_json.get("evidence") or [], 1):
                short_eid = ev.get("id") or f"E{ordinal}"
                full_eid = f"{pid}:{short_eid}"
                excerpts = ev.get("article_excerpt") or []
                content = "\n".join(str(x).strip() for x in excerpts if str(x).strip()) if isinstance(excerpts, list) else str(excerpts).strip()
                if not content:
                    continue
                src_loc = ev.get("source") or {}
                section = str(src_loc.get("section") or "正文")
                fig_or_tab = src_loc.get("figure_or_table")
                ev_type = (ev.get("evidence_type") or "experiment").lower()
                role = "reference" if ev_type == "reference" else "article"
                figures_list = [str(fig_or_tab)] if fig_or_tab and re.match(r"fig", str(fig_or_tab), re.I) else []
                tables_list = [str(fig_or_tab)] if fig_or_tab and re.match(r"tab", str(fig_or_tab), re.I) else []

                linked_aids = []
                linked_set = set()
                for iid in ev.get("image_refs") or []:
                    for aid in assets_by_img_id.get(iid, []):
                        if aid not in linked_set:
                            linked_set.add(aid)
                            linked_aids.append((full_eid, aid, "image_ref"))
                if not linked_aids and fig_or_tab:
                    for aid in assets_by_label.get(str(fig_or_tab).lower(), []):
                        if aid not in linked_set:
                            linked_set.add(aid)
                            linked_aids.append((full_eid, aid, "explicit_mention"))
                for tm in TABLE_MENTION_RE.finditer(f"{fig_or_tab or ''} {content}"):
                    tkey = f"table {tm.group(1)}"
                    if f"Table {tm.group(1)}" not in tables_list:
                        tables_list.append(f"Table {tm.group(1)}")
                    for aid in assets_by_label.get(tkey, []):
                        if aid not in linked_set:
                            linked_set.add(aid)
                            linked_aids.append((full_eid, aid, "table_mention"))
                asset_links.extend(linked_aids)

                # Infer page from linked figure if available, else 1
                page_no = 1
                if linked_aids:
                    first_aid = linked_aids[0][1]
                    matched_asset = next((a for a in assets if a["id"] == first_aid), None)
                    if matched_asset and matched_asset["page"]:
                        page_no = matched_asset["page"]

                evidence.append({
                    "id": full_eid, "paper_id": pid, "ordinal": ordinal, "page": page_no,
                    "section": section, "content": content, "role": role,
                    "figures": figures_list, "tables": tables_list,
                })

            if not evidence:
                continue
            graph = build_mars_mm_knowledge(paper, evidence, data_json, refs_by_pid.get(pid))
            prepared.append((paper, evidence, graph, assets, asset_links))

        reports = []
        with self.store.corpus_lock, self.store.lock, self.store.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if replace_existing:
                for table in ("evidence_assets", "paper_assets", "evidence_fts", "vectors", "edges", "nodes", "trajectories", "evidence", "papers"):
                    connection.execute(f"DELETE FROM {table}")
            count = connection.execute("SELECT count(*) FROM papers").fetchone()[0]
            existing = {row[0] for row in connection.execute("SELECT id FROM papers")}
            additional = len({paper["id"] for paper, _, _, _, _ in prepared} - existing)
            if count + additional > self.store.settings.max_papers:
                raise ValueError(f"当前语料上限为 {self.store.settings.max_papers} 篇，请调大 SCIENCE_MAX_PAPERS 后重试")
            changed = False
            for paper, evidence, (nodes, edges, paths), assets, asset_links in prepared:
                paper_id = paper["id"]
                if paper_id in existing and not refresh:
                    reports.append({"paper_id": paper_id, "status": "unchanged"})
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
                self._insert_assets(connection, assets, asset_links)
                reports.append({"paper_id": paper_id, "status": "imported", "evidence": len(evidence),
                                "assets": len(assets), "trajectories": len(paths), "domain_id": paper["metadata"]["domain_id"]})
                existing.add(paper_id)
                changed = True
            if changed:
                self.store.rebuild_vectors(connection)
        return {"imported": sum(1 for r in reports if r["status"] == "imported"),
                "unchanged": sum(1 for r in reports if r["status"] == "unchanged"),
                "stats": self.store.stats()}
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
