from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import pymupdf

from app.science_agent.agent import ScientificAgent
from app.science_agent.api import create_app
from app.science_agent.config import Settings
from app.science_agent.generation import audit_draft
from app.science_agent.ingest import CorpusImporter, page_text
from app.science_agent.retrieval import EvidenceWorkspace, ScientificRetriever, reciprocal_rank_fusion
from app.science_agent.store import ScienceStore
from app.science_agent.text import clean_page


def make_pdf(path, text, title="Fixture scientific paper"):
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 540, 780), text, fontsize=11)
        document.set_metadata({"title": title})
        document.save(path)
    return path


PAPER_TEXT = """ABSTRACT
PathAnchor organizes source-linked evidence for scientific agents.
A controller uses three read-only tools under a six-call budget.
Material, Sensor, Signal and System roles retain source provenance.
The strain sensor produces a resistance response for motion monitoring.
No clinical validation was performed and deployment was not established.
"""

PLAN_TEXT = """MARS Graph research plan
This proposal compares functional trajectories and source evidence.
Conditions and integration must be checked before combining studies.
Candidate performance is a hypothesis, not a validated experiment.
The experimental conditions and source provenance remain separate.
"""


class CorpusFixture:
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.settings = Settings(data_dir=self.root / "data", storage_backend="sqlite", llm_enabled=False, extract_on_import=False)
        self.store = ScienceStore(self.settings)
        self.paper = make_pdf(self.root / "source.pdf", PAPER_TEXT)
        self.plan = make_pdf(self.root / "plan.pdf", PLAN_TEXT, "MARS Graph proposal")
        self.importer = CorpusImporter(self.store)

    def tearDown(self):
        self.temp.cleanup()

    def seed(self):
        return self.importer.import_documents([
            {"path": self.paper}, {"path": self.plan, "kind": "research_plan"}])


class CorpusTests(CorpusFixture, unittest.TestCase):
    def test_complete_import_and_idempotency_survive_reopen(self):
        first = self.seed()
        self.assertEqual(first["stats"]["papers"], 2)
        self.assertEqual(first["stats"]["evidence"], first["stats"]["vectors"])
        again = self.seed()
        self.assertEqual([item["status"] for item in again["documents"]], ["unchanged", "unchanged"])
        self.assertEqual(first["stats"], again["stats"])
        reopened = ScienceStore(self.settings)
        self.assertEqual(reopened.stats(), first["stats"])
        with reopened.connect() as connection:
            self.assertEqual(list(connection.execute("PRAGMA foreign_key_check")), [])
        self.assertTrue(ScientificRetriever(reopened).search("read-only tools and six-call budget"))

    def test_source_identity_is_scoped_to_each_paper(self):
        self.seed()
        graph = self.store.graph()
        mentions = [node for node in graph["nodes"] if node["concept_key"] == "evidence"]
        self.assertEqual(len(mentions), 2)
        self.assertNotEqual(mentions[0]["id"], mentions[1]["id"])
        self.assertNotEqual(mentions[0]["paper_id"], mentions[1]["paper_id"])
        self.assertTrue(all(edge["evidence_ids"] for edge in graph["edges"]))
        self.assertTrue(all(edge["relation"] == "DISCUSSES" for edge in graph["edges"]))

    def test_embedding_failure_rolls_back_entire_index(self):
        self.importer.import_documents([{"path": self.paper}])
        before = self.store.stats()
        with patch.object(self.store.embeddings, "fit", side_effect=RuntimeError("simulated index failure")):
            with self.assertRaises(RuntimeError):
                self.importer.import_documents([{"path": self.plan, "kind": "research_plan"}])
        self.assertEqual(before, self.store.stats())
        self.assertEqual(self.store.lexical_search("MARS"), [])

    def test_startup_keeps_current_vectors_and_revision(self):
        self.seed()
        revision = self.store.corpus_revision()
        with patch.object(self.store.embeddings, "fit", side_effect=AssertionError("unnecessary rebuild")):
            self.assertFalse(self.store.ensure_vectors())
        self.assertEqual(self.store.corpus_revision(), revision)

    def test_model_change_rebuild_is_atomic(self):
        self.seed()
        revision = self.store.corpus_revision()
        before = self.store.stats()
        with patch.object(self.store.embeddings, "matches", return_value=False), patch.object(
            self.store.embeddings, "fit", side_effect=RuntimeError("model failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                self.store.ensure_vectors()
        self.assertEqual(self.store.stats(), before)
        self.assertEqual(self.store.corpus_revision(), revision)
        with patch.object(self.store.embeddings, "matches", return_value=False):
            self.assertTrue(self.store.ensure_vectors())
        self.assertNotEqual(self.store.corpus_revision(), revision)

    def test_invalid_path_annotation_is_not_published(self):
        annotation = {"schema": "MS3", "page": 1, "status": "reported", "statement": "fabricated mechanism",
                      "roles": {"Material": {"label": "invented alloy", "anchor": "an alloy that does not exist"}}}
        with self.assertRaisesRegex(ValueError, "找不到原文锚点"):
            self.importer.import_documents([{"path": self.paper, "annotations": [annotation]}])
        self.assertEqual(self.store.stats()["papers"], 0)

    def test_partial_path_preserves_missing_roles_and_relations(self):
        annotation = {"schema": "MS3", "page": 1, "status": "partial", "statement": "Only an evidenced sensor is present",
                      "roles": {"Sensor": {"label": "strain sensor", "anchor": "strain sensor"}}}
        self.importer.import_documents([{"path": self.paper, "annotations": [annotation]}])
        path = self.store.graph()["trajectories"][0]
        self.assertEqual(list(path["roles"]), ["Sensor"])
        self.assertEqual(len(path["edge_ids"]), 0)
        self.assertIn("缺失角色: Material", path["gaps"])
        self.assertIn("缺失关系证据: Sensor → Signal", path["gaps"])

    def test_research_plan_cannot_become_reported_experiment(self):
        annotation = {"schema": "MARS", "page": 1, "status": "reported", "statement": "not established", "roles": {}}
        with self.assertRaisesRegex(ValueError, "研究计划"):
            self.importer.import_documents([{"path": self.plan, "kind": "research_plan", "annotations": [annotation]}])

    def test_architecture_reference_is_excluded_from_research_corpus(self):
        with self.assertRaisesRegex(ValueError, "架构参考论文"):
            self.importer.import_documents([{"path": self.paper, "metadata": {"purpose": "architecture_reference_only"}}])
        self.assertEqual(self.store.stats()["papers"], 0)

    def test_size_limit_rejects_instead_of_silently_truncating(self):
        restricted = ScienceStore(replace(self.settings, data_dir=self.root / "restricted", max_papers=1))
        with self.assertRaisesRegex(ValueError, "最多"):
            CorpusImporter(restricted).import_documents([{"path": self.paper}, {"path": self.plan}])
        self.assertEqual(restricted.stats()["papers"], 0)

    def test_invalid_scanned_document_does_not_publish_empty_vectors(self):
        source = self.root / "empty.pdf"
        with pymupdf.open() as document:
            document.new_page()
            document.save(source)
        with self.assertRaisesRegex(ValueError, "OCR"):
            self.importer.import_documents([{"path": source}])
        self.assertEqual(self.store.stats()["vectors"], 0)

    def test_pdf_margin_numbers_removed_while_measurements_remain(self):
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((70, 100), "Force measurement and margin line number", fontsize=11)
            page.insert_text((490, 100), "123", fontsize=5)
            page.insert_text((80, 140), "50", fontsize=11)
            parsed = page_text(page, line_numbered=True)
        self.assertNotIn("123", parsed)
        self.assertIn("50", parsed)
        self.assertEqual(clean_page("measured voltage\n50"), "measured voltage\n50")

    def test_scope_filter_and_out_of_domain_abstention(self):
        self.seed()
        paper_id = next(item["id"] for item in self.store.list_papers() if item["source_name"] == "source.pdf")
        result = ScientificAgent(self.store).run("PathAnchor read-only tools and budget", [paper_id], use_llm=False)
        self.assertTrue(result["evidence"])
        self.assertTrue(all(item["paper_id"] == paper_id for item in result["evidence"]))
        result = ScientificAgent(self.store).run("火星地下海洋的独角兽基因序列是什么？", use_llm=False)
        self.assertEqual(result["status"], "insufficient")
        self.assertEqual(result["claims"], [])
        self.assertLessEqual(result["tool_calls"], 6)

    def test_fts_input_cannot_change_query_syntax(self):
        self.seed()
        self.store.lexical_search('" OR 1=1; DROP TABLE papers; -- *')
        self.assertEqual(self.store.stats()["papers"], 2)

    def test_absent_named_work_cannot_be_replaced_by_generic_term_matches(self):
        self.importer.import_documents([{"path": self.plan, "kind": "research_plan"}])
        result = ScientificAgent(self.store).run("PathAnchor source evidence and experimental conditions", use_llm=False)
        self.assertEqual(result["status"], "insufficient")
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["claims"], [])
        present = ScientificAgent(self.store).run("MARS Graph source evidence conditions", use_llm=False)
        self.assertTrue(present["evidence"])

    def test_unexposed_evidence_is_not_openable(self):
        self.seed()
        paper_id = self.store.list_papers()[0]["id"]
        workspace = EvidenceWorkspace(ScientificRetriever(self.store), budget=3)
        with self.assertRaisesRegex(ValueError, "尚未暴露"):
            workspace.inspect_evidence([paper_id + ":E0001"])
        self.assertEqual(workspace.opened, {})
        workspace.search_ms3("source evidence")
        with self.assertRaisesRegex(ValueError, "已暴露"):
            workspace.trace_paths(["hidden_paper"], "source evidence")
        self.assertEqual(len(workspace.calls), 3)
        with self.assertRaisesRegex(ValueError, "预算"):
            workspace.search_ms3("another query")
        self.assertEqual(len(workspace.calls), 3)

    def test_offline_mode_is_auditable_and_persistent(self):
        self.seed()
        result = ScientificAgent(self.store).run("evidence provenance and boundary", use_llm=False)
        self.assertEqual(result["generation_mode"], "extractive")
        self.assertEqual(result["status"], "evidence_only")
        self.assertTrue(result["citation_audit"]["passed"])
        opened = {item["id"]: item for item in result["evidence"]}
        for claim in result["claims"]:
            for citation in claim["citations"]:
                self.assertIn(citation["quote"], opened[citation["evidence_id"]]["content"])
        self.assertEqual(self.store.get_run(result["run_id"]), result)

    def test_generation_failure_falls_back_without_leaking_upstream_message(self):
        self.seed()
        self.store.settings = replace(self.settings, llm_enabled=True, llm_api_key="test-key-only")
        def fail(*args):
            raise RuntimeError("private-key-should-not-escape")
        result = ScientificAgent(self.store, draft_generator=fail).run("PathAnchor tools budget")
        self.assertEqual(result["generation_mode"], "extractive")
        self.assertNotIn("private-key-should-not-escape", json.dumps(result))

    def test_all_rejected_model_claims_fall_back_to_available_source_text(self):
        self.seed()
        self.store.settings = replace(self.settings, llm_enabled=True, llm_api_key="test-key-only")
        def fabricated(*args):
            return {"status": "supported", "claims": [{"text": "Invented result.", "citations": [
                {"evidence_id": "P_hidden:E9999", "quote": "A fabricated supporting quote"}]}], "boundary": []}
        result = ScientificAgent(self.store, draft_generator=fabricated).run("PathAnchor tools budget")
        self.assertEqual(result["generation_mode"], "extractive")
        self.assertEqual(result["status"], "evidence_only")
        self.assertTrue(result["claims"])
        self.assertTrue(result["citation_audit"]["generation_rejected_claims"])

    def test_model_backend_mismatch_requires_explicit_reindex(self):
        self.seed()
        self.store.embeddings.settings = replace(self.settings, embedding_backend="bge-m3")
        with self.assertRaisesRegex(ValueError, "reindex"):
            self.store.vector_search("PathAnchor")

    def test_other_store_update_is_detected_before_final_answer(self):
        self.importer.import_documents([{"path": self.paper}])
        self.store.settings = replace(self.settings, llm_enabled=True, llm_api_key="test-key-only")
        other = ScienceStore(self.settings)
        def update_other_instance(settings, question, opened, paths):
            CorpusImporter(other).import_documents([{"path": self.plan}])
            return {"status": "insufficient", "claims": [], "boundary": []}
        with self.assertRaisesRegex(ValueError, "其他进程更新"):
            ScientificAgent(self.store, draft_generator=update_other_instance).run("PathAnchor tools")

    def test_query_freezes_corpus_until_answer_finishes(self):
        self.importer.import_documents([{"path": self.paper}])
        self.store.settings = replace(self.settings, llm_enabled=True, llm_api_key="test-key-only")
        entered, release = threading.Event(), threading.Event()
        def hold(settings, question, opened, paths):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test timed out")
            item = opened[0]
            return {"status": "partial", "claims": [{"text": "The manuscript reports a bounded evidence controller.",
                    "citations": [{"evidence_id": item["id"], "quote": item["content"][:100]}]}], "boundary": ["Source scope only."]}
        with ThreadPoolExecutor(max_workers=2) as pool:
            run = pool.submit(ScientificAgent(self.store, draft_generator=hold).run, "PathAnchor evidence tools")
            self.assertTrue(entered.wait(5))
            future = pool.submit(self.importer.import_documents, [{"path": self.plan}])
            try:
                time.sleep(.05)
                self.assertFalse(future.done())
                self.assertEqual(self.store.stats()["papers"], 1)
            finally:
                release.set()
            result = run.result(timeout=5)
            future.result(timeout=5)
        self.assertTrue(all(item["source_name"] == "source.pdf" for item in result["evidence"]))
        self.assertEqual(self.store.stats()["papers"], 2)


class CitationAuditTests(unittest.TestCase):
    def test_prose_reference_must_match_the_claim_citation(self):
        opened = {"P_source:E0001": {"content": "A bounded evidence workspace was reported.", "paper_title": "Bounded Evidence"}}
        claim = {"text": "P_source:E0001 reports a bounded workspace.", "citations": [
            {"evidence_id": "P_source:E0001", "quote": "A bounded evidence workspace"}]}
        result = audit_draft({"status": "supported", "claims": [claim], "boundary": []}, opened)
        self.assertEqual(result["status"], "supported")
        self.assertIn("Bounded Evidence", result["claims"][0]["text"])
        claim["text"] = "P_unopened:E0099 reports success."
        result = audit_draft({"status": "supported", "claims": [claim], "boundary": []}, opened)
        self.assertEqual(result["status"], "insufficient")

    def test_unopened_ids_cannot_be_smuggled_through_boundaries(self):
        result = audit_draft({"claims": [], "boundary": ["P_hidden:E0001 proves a result."]}, {})
        self.assertNotIn("P_hidden", " ".join(result["boundary"]))

    def test_fabricated_ids_and_non_source_quotes_are_removed(self):
        record = {"content": "A source reports three read-only tools under a six-call budget."}
        opened = {"P_source:E0001": record}
        draft = {"status": "supported", "claims": [
            {"text": "Valid bounded controller.", "citations": [{"evidence_id": "P_source:E0001", "quote": "three read-only tools under a six-call budget"}]},
            {"text": "Invented number.", "citations": [{"evidence_id": "P_source:E0001", "quote": "The success rate was 100 percent."}]},
            {"text": "Unopened source.", "citations": [{"evidence_id": "P_hidden:E0001", "quote": "three read-only tools"}]},
            {"text": "No citation.", "citations": []}], "boundary": []}
        result = audit_draft(draft, opened)
        self.assertEqual(len(result["claims"]), 1)
        self.assertEqual(len(result["citation_audit"]["rejected_claims"]), 3)
        self.assertEqual(result["status"], "partial")
        self.assertFalse(result["citation_audit"]["semantic_entailment_checked"])

    def test_rrf_accumulates_overlap_without_raw_score_leakage(self):
        rows = reciprocal_rank_fusion([
            ("vector", [{"id": "a", "score": .9}, {"id": "both", "score": .1}], 1),
            ("graph", [{"id": "z", "score": 99999}, {"id": "both", "score": 1}], 1)])
        self.assertEqual(rows[0]["id"], "both")
        self.assertEqual(set(rows[0]["channels"]), {"vector", "graph"})


class ApiTests(CorpusFixture, unittest.TestCase):
    def test_pages_query_citations_and_source_file(self):
        self.seed()
        with TestClient(create_app(self.settings)) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/assets/app.js").status_code, 200)
            result = client.post("/api/query", json={"query": "PathAnchor source evidence and budget", "use_llm": False})
            self.assertEqual(result.status_code, 200, result.text)
            data = result.json()
            for item in data["evidence"]:
                self.assertEqual(client.get(f"/api/evidence/{item['id']}").status_code, 200)
                response = client.get(f"/api/papers/{item['paper_id']}/file")
                self.assertTrue(response.content.startswith(b"%PDF-"))
            self.assertEqual(client.get("/api/runs/" + data["run_id"]).json()["run_id"], data["run_id"])
            self.assertEqual(client.get("/api/evidence/not-found").status_code, 404)
            self.assertEqual(client.get("/api/papers/unknown/file").status_code, 404)

    def test_query_validation_and_sse_final(self):
        self.seed()
        with TestClient(create_app(self.settings)) as client:
            self.assertEqual(client.post("/api/query", json={"query": "  "}).status_code, 422)
            self.assertEqual(client.post("/api/query", json={"query": "x", "mode": "invalid"}).status_code, 422)
            self.assertEqual(client.post("/api/query", json={"query": "PathAnchor", "paper_ids": ["hidden"]}).status_code, 400)
            response = client.post("/api/query/stream", json={"query": "PathAnchor tools budget", "use_llm": False})
            self.assertEqual(response.status_code, 200)
            self.assertIn("event: progress", response.text)
            self.assertIn("event: final", response.text)
            self.assertNotIn("event: error", response.text)

    def test_background_upload_and_deduplication(self):
        with TestClient(create_app(self.settings)) as client:
            response = client.post("/api/import", files={"files": ("source.pdf", self.paper.read_bytes(), "application/pdf")})
            self.assertEqual(response.status_code, 202, response.text)
            job_id = response.json()["job_id"]
            for _ in range(100):
                status = client.get("/api/import/" + job_id).json()
                if status["status"] in {"completed", "failed"}:
                    break
                time.sleep(.02)
            self.assertEqual(status["status"], "completed", status)
            self.assertEqual(client.get("/api/stats").json()["papers"], 1)
            self.assertEqual(client.post("/api/import", files={"files": ("x.txt", b"x")}).status_code, 400)
            self.assertEqual(client.post("/api/import", files={"files": ("x.pdf", b"")}).status_code, 400)


class MarsMultimodalTests(CorpusFixture, unittest.TestCase):
    def test_mars_schema_and_condition_gate(self):
        from app.science_agent.multimodal import evaluate_condition_gate, strip_thinking_and_fences
        from app.science_agent.extraction import resolve_trajectories

        self.assertEqual(strip_thinking_and_fences("<think>\nreasoning\n</think>\n```json\n{\"ok\":1}\n```"), '{"ok":1}')
        lookup = {("P_1:E0001", "Q1"): {"page": 1, "anchor": "TiO2 anode dye-sensitized solar cell yields 2.59% PCE under AM 1.5G"}}
        resolved = resolve_trajectories({
            "trajectories": [{
                "status": "reported",
                "statement": "TiO2 阳极用于染料敏化太阳能电池",
                "roles": {
                    "Material": {"label": "TiO2", "evidence_id": "P_1:E0001", "quote_id": "Q1"},
                    "Architecture": {"label": "TiO2 anode", "evidence_id": "P_1:E0001", "quote_id": "Q1"},
                    "Response": {"label": "2.59% PCE", "evidence_id": "P_1:E0001", "quote_id": "Q1"},
                    "System": {"label": "dye-sensitized solar cell", "evidence_id": "P_1:E0001", "quote_id": "Q1"},
                },
                "transitions": [
                    {"from": "Material", "to": "Architecture", "evidence_id": "P_1:E0001", "quote_id": "Q1"},
                    {"from": "Architecture", "to": "Response", "evidence_id": "P_1:E0001", "quote_id": "Q1"},
                    {"from": "Response", "to": "System", "evidence_id": "P_1:E0001", "quote_id": "Q1"},
                ],
                "conditions": [{"text": "AM 1.5G 光照", "evidence_id": "P_1:E0001", "quote_id": "Q1"}],
            }]
        }, lookup)
        self.assertEqual(resolved[0]["schema"], "MARS")
        self.assertEqual(resolved[0]["status"], "reported")

        # Condition-Compatibility Gate G(i,j): compatible vs mismatch vs insufficient
        checks_ok = evaluate_condition_gate([
            {"sample": "CNT/CB", "quantity": "delta_R/R0", "unit": "%", "value": "450", "conditions": {"strain": "60%"}},
            {"sample": "CNT/CB-Ag", "quantity": "delta_R/R0", "unit": "%", "value": "920", "conditions": {"strain": "60%"}},
        ])
        self.assertEqual(checks_ok[0]["status"], "compatible")
        self.assertTrue(checks_ok[0]["compatible"])

        checks_mis = evaluate_condition_gate([
            {"sample": "CNT/CB", "quantity": "delta_R/R0", "unit": "%", "value": "450", "conditions": {"strain": "30%"}},
            {"sample": "CNT/CB-Ag", "quantity": "delta_R/R0", "unit": "%", "value": "920", "conditions": {"strain": "60%"}},
        ])
        self.assertEqual(checks_mis[0]["status"], "condition-mismatch")
        self.assertFalse(checks_mis[0]["compatible"])

        checks_ins = evaluate_condition_gate([
            {"sample": "SampleA", "quantity": "PCE", "unit": "%", "value": "2.5", "conditions": {}},
            {"sample": "SampleB", "quantity": "PCE", "unit": "%", "value": "3.1", "conditions": {"illumination": "AM 1.5G"}},
        ])
        self.assertEqual(checks_ins[0]["status"], "insufficient-evidence")

    def test_asset_and_table_audit_blocks_unopened_assets(self):
        opened = {"P_1:E0001": {"content": "TiO2 anode achieved 2.59% PCE under AM 1.5G.", "paper_title": "DSSC Paper", "asset_ids": ["P_1:IMG_001"]}}
        opened_assets = {"P_1:IMG_001": {"id": "P_1:IMG_001", "paper_id": "P_1", "label": "Fig. 1"}}
        draft = {
            "status": "supported",
            "claims": [{
                "text": "TiO2 anode achieved 2.59% PCE.",
                "citations": [{"evidence_id": "P_1:E0001", "quote": "TiO2 anode achieved 2.59% PCE"}],
                "asset_ids": ["P_1:IMG_001", "P_1:IMG_FAKE"],
            }],
            "comparison_table": {
                "title": "DSSC 对比",
                "columns": ["样本", "PCE"],
                "condition_status": "compatible",
                "rows": [[{"value": "2a", "evidence_id": "P_1:E0001"}, {"value": "2.59%", "evidence_id": "P_HIDDEN:E9"}]],
            },
            "boundary": [],
        }
        audited = audit_draft(draft, opened, opened_assets)
        self.assertEqual(audited["claims"][0]["asset_ids"], ["P_1:IMG_001"])
        self.assertEqual(audited["comparison_table"]["unverified_cells"], 1)
        self.assertTrue(any("未在本次工作区打开的图像引用" in b for b in audited["boundary"]))

    def test_mars_mm_import_and_multimodal_api(self):
        dataset_dir = Path(r"D:\mars_mm_300")
        if not (dataset_dir / "corpus/mars_data_v1.8/record_inventory.jsonl").is_file():
            self.skipTest("D:\\mars_mm_300 not present")
        report = self.importer.import_mars_mm(dataset_dir, limit=3)
        self.assertEqual(report["imported"], 3)
        self.assertGreater(report["stats"]["assets"], 0)
        self.assertGreater(report["stats"]["trajectories"], 0)
        self.assertTrue(report["stats"]["domains"])

        # Mock server Qwen VLM observer to verify end-to-end Observation Ledger & condition gate wiring.
        def fake_vlm(settings, question, opened_ev, opened_assets):
            return {
                "enabled": True, "model": "server-qwen-test",
                "inspected_asset_ids": [a["id"] for a in opened_assets[:2]],
                "observations": [
                    {"sample": "2a", "mars_role": "Response", "asset_id": opened_assets[0]["id"], "panel_or_trace": "Fig. 5",
                     "observation": "IPCE reaches 80%", "quantity": "IPCE", "value": "80", "unit": "%", "conditions": {"illumination": "AM 1.5G"}},
                    {"sample": "2c", "mars_role": "Response", "asset_id": opened_assets[0]["id"], "panel_or_trace": "Fig. 5",
                     "observation": "Lower IPCE", "quantity": "IPCE", "value": "45", "unit": "%", "conditions": {"illumination": "0.5 sun"}},
                ],
                "sample_links": [],
                "condition_checks": [{
                    "left_sample": "2a", "right_sample": "2c", "quantity": "ipce",
                    "status": "condition-mismatch", "compatible": False, "reason": "光照条件不一致",
                }],
            }

        self.store.settings = replace(self.settings, vlm_enabled=True, vlm_base_url="http://127.0.0.1:8000/v1")
        result = ScientificAgent(self.store, vlm_observer=fake_vlm).run(
            "2-thiohydantoin dye-sensitized solar cell IPCE PCE", use_llm=False, use_vlm=True
        )
        self.assertTrue(result["assets"])
        self.assertTrue(result["observation_ledger"]["enabled"])
        self.assertTrue(any("条件门控提示" in b for b in result["boundary"]))

        with TestClient(create_app(self.store.settings)) as client:
            first_asset = next(a for a in result["assets"] if a.get("kind") != "table")
            img_resp = client.get(first_asset["image_url"])
            self.assertEqual(img_resp.status_code, 200)
            self.assertGreater(len(img_resp.content), 100)
            pdf_resp = client.get(f"/api/papers/{first_asset['paper_id']}/file")
            self.assertEqual(pdf_resp.status_code, 200)
            self.assertTrue(pdf_resp.content.startswith(b"%PDF-"))

            # Verify XML <table-wrap> lossless table extraction into kind='table' assets
            paper_assets_resp = client.get(f"/api/papers/{first_asset['paper_id']}/assets")
            self.assertEqual(paper_assets_resp.status_code, 200)
            all_assets = self.store.list_assets(limit=100)
            table_assets = [a for a in all_assets if a.get("kind") == "table"]
            self.assertGreater(len(table_assets), 0)
            self.assertTrue(table_assets[0]["metadata"].get("headers"))
            self.assertTrue(table_assets[0]["metadata"].get("rows"))
            self.assertIn("|", table_assets[0]["metadata"].get("table_markdown", ""))


if __name__ == "__main__":
    unittest.main()
