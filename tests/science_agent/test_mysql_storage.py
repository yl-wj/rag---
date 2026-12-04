from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid

from app.science_agent.agent import ScientificAgent
from app.science_agent.config import Settings
from app.science_agent.ingest import CorpusImporter
from app.science_agent.mysql_service import admin_connection
from app.science_agent.store import ScienceStore
from dotenv import dotenv_values
from test_science_agent import make_pdf, PAPER_TEXT, PLAN_TEXT


@unittest.skipUnless(os.environ.get("SCIENCE_TEST_MYSQL") == "1", "Set SCIENCE_TEST_MYSQL=1 to run against the dedicated MySQL instance")
class MySQLStorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = Settings.from_env()
        cls.database = "science_agent_test_" + uuid.uuid4().hex[:10]
        with admin_connection(cls.runtime) as connection, connection.cursor() as cursor:
            cursor.execute(f"CREATE DATABASE `{cls.database}` CHARACTER SET utf8mb4 COLLATE utf8mb4_bin")

    @classmethod
    def tearDownClass(cls):
        if not cls.database.startswith("science_agent_test_") or len(cls.database) != 29:
            raise RuntimeError("Unexpected integration-test database name")
        with admin_connection(cls.runtime) as connection, connection.cursor() as cursor:
            cursor.execute(f"DROP DATABASE `{cls.database}`")

    def setUp(self):
        from app.science_agent.mysql_service import ADMIN_ENV
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        password = dotenv_values(ADMIN_ENV)["SCIENCE_MYSQL_ROOT_PASSWORD"]
        settings = replace(self.runtime, data_dir=self.root / "data", mysql_database=self.database,
                           mysql_user="root", mysql_password=password, llm_enabled=False, extract_on_import=False)
        self.store = ScienceStore(settings)
        with self.store.connect() as connection:
            for table in ["evidence_fts", "papers", "index_meta", "runs"]:
                connection.execute(f"DELETE FROM {table}")
        self.first = make_pdf(self.root / "study.pdf", PAPER_TEXT, "Evidence controller study")
        self.second = make_pdf(self.root / "experiment.pdf", PLAN_TEXT, "Sensor experiment")

    def tearDown(self):
        self.temp.cleanup()

    def test_mysql_persistence_fulltext_vectors_graph_and_scope(self):
        importer = CorpusImporter(self.store)
        result = importer.import_documents([{"path": self.first}, {"path": self.second}])
        self.assertEqual(result["stats"]["storage_backend"], "mysql")
        self.assertEqual(result["stats"]["papers"], 2)
        self.assertEqual(result["stats"]["evidence"], result["stats"]["vectors"])
        self.assertTrue(self.store.lexical_search("PathAnchor source evidence"))
        self.assertTrue(self.store.vector_search("PathAnchor tools budget"))
        paper_id = result["documents"][0]["paper_id"]
        answer = ScientificAgent(self.store).run("PathAnchor tools budget", [paper_id], use_llm=False)
        self.assertTrue(answer["claims"])
        self.assertTrue(all(item["paper_id"] == paper_id for item in answer["evidence"]))
        self.assertEqual(self.store.get_run(answer["run_id"]), answer)
        reopened = ScienceStore(self.store.settings)
        self.assertEqual(reopened.stats()["papers"], 2)
        self.assertTrue(all(edge["evidence_ids"] for edge in reopened.graph()["edges"]))

    def test_mysql_index_failure_rolls_back_data_fulltext_and_vectors(self):
        importer = CorpusImporter(self.store)
        importer.import_documents([{"path": self.first}])
        before = self.store.stats()
        with patch.object(self.store.embeddings, "fit", side_effect=RuntimeError("index failure")):
            with self.assertRaises(RuntimeError):
                importer.import_documents([{"path": self.second}])
        self.assertEqual(before, self.store.stats())
        self.assertEqual(self.store.lexical_search("MARS"), [])

    def test_mysql_dedup_and_untrusted_query_do_not_modify_schema(self):
        importer = CorpusImporter(self.store)
        importer.import_documents([{"path": self.first}])
        again = importer.import_documents([{"path": self.first}])
        self.assertEqual(again["documents"][0]["status"], "unchanged")
        self.store.lexical_search('" OR 1=1; DROP TABLE papers; -- *')
        self.assertEqual(self.store.stats()["papers"], 1)
