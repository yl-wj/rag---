from contextlib import contextmanager
from datetime import datetime, timezone
import json
import sqlite3
import threading
import uuid

import numpy as np

from .config import Settings
from .embeddings import EmbeddingIndex
from .text import query_terms


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY, source_name TEXT NOT NULL, title TEXT NOT NULL,
    kind TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE, page_count INTEGER NOT NULL,
    metadata TEXT NOT NULL, imported_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evidence (
    id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL, page INTEGER NOT NULL, section TEXT NOT NULL,
    content TEXT NOT NULL, role TEXT NOT NULL, figures TEXT NOT NULL, tables TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evidence_paper ON evidence(paper_id, ordinal);
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    label TEXT NOT NULL, node_type TEXT NOT NULL, concept_key TEXT NOT NULL,
    properties TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS nodes_concept ON nodes(concept_key);
CREATE TABLE IF NOT EXISTS edges (
    id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    source TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    target TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    relation TEXT NOT NULL, evidence_ids TEXT NOT NULL, status TEXT NOT NULL,
    properties TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trajectories (
    id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    schema_name TEXT NOT NULL, statement TEXT NOT NULL, status TEXT NOT NULL,
    roles TEXT NOT NULL, node_ids TEXT NOT NULL, edge_ids TEXT NOT NULL,
    evidence_ids TEXT NOT NULL, gaps TEXT NOT NULL, conditions TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vectors (
    evidence_id TEXT PRIMARY KEY REFERENCES evidence(id) ON DELETE CASCADE,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS index_meta (meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, result TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(
    evidence_id UNINDEXED, paper_id UNINDEXED, terms, tokenize='unicode61'
);
"""


class ScienceStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.RLock()
        self.corpus_lock = threading.Lock()
        self.embeddings = EmbeddingIndex(settings)
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            if settings.storage_backend == "mysql":
                from .mysql_backend import MYSQL_SCHEMA
                connection.executescript(MYSQL_SCHEMA)
            else:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        if self.settings.storage_backend == "mysql":
            from .mysql_backend import MySQLSession
            connection = MySQLSession(self.settings)
        else:
            connection = sqlite3.connect(self.settings.database_path, timeout=60)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def unpack(row):
        if row is None:
            return None
        value = dict(row)
        for key in ("metadata", "paper_metadata", "properties", "figures", "tables", "evidence_ids", "roles", "node_ids", "edge_ids", "gaps", "conditions"):
            if key in value:
                value[key] = json.loads(value[key])
        return value

    def stats(self):
        with self.lock, self.connect() as connection:
            result = {name: connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for name, table in [
                ("papers", "papers"), ("evidence", "evidence"), ("vectors", "vectors"),
                ("nodes", "nodes"), ("edges", "edges"), ("trajectories", "trajectories"),
            ]}
            row = connection.execute("SELECT meta_value FROM index_meta WHERE meta_key='embedding'").fetchone()
            meta = json.loads(row[0]) if row else {}
            result.update({"embedding_backend": meta.get("backend", self.settings.embedding_backend),
                           "vector_dimension": meta.get("dimension", 0), "generation_available": self.settings.generation_available,
                           "tool_budget": self.settings.tool_budget, "storage_backend": self.settings.storage_backend,
                           "storage": "MySQL / vector BLOB + fulltext / property graph" if self.settings.storage_backend == "mysql" else "SQLite / exact cosine + FTS5 / property graph"})
            return result

    def list_papers(self):
        with self.lock, self.connect() as connection:
            return [self.unpack(row) for row in connection.execute(
                "SELECT p.*, (SELECT count(*) FROM evidence e WHERE e.paper_id=p.id) AS evidence_count "
                "FROM papers p ORDER BY imported_at, id")]

    def get_paper(self, paper_id):
        with self.lock, self.connect() as connection:
            return self.unpack(connection.execute("SELECT * FROM papers WHERE id=?", (paper_id,)).fetchone())

    def get_evidence(self, ids: list[str]):
        if not ids:
            return []
        with self.lock, self.connect() as connection:
            rows = connection.execute(
                "SELECT e.*, p.title AS paper_title, p.kind AS paper_kind, p.metadata AS paper_metadata, p.source_name "
                "FROM evidence e JOIN papers p ON p.id=e.paper_id "
                f"WHERE e.id IN ({','.join('?' for _ in ids)})", ids).fetchall()
            found = {row["id"]: self.unpack(row) for row in rows}
            return [found[identifier] for identifier in ids if identifier in found]

    def index_metadata(self, connection):
        row = connection.execute("SELECT meta_value FROM index_meta WHERE meta_key='embedding'").fetchone()
        return json.loads(row[0]) if row else None

    def corpus_revision(self):
        with self.lock, self.connect() as connection:
            row = connection.execute("SELECT meta_value FROM index_meta WHERE meta_key='revision'").fetchone()
            return row[0] if row else "initial"

    def context_ids(self, identifiers):
        if not identifiers:
            return {}
        with self.lock, self.connect() as connection:
            result = {}
            for identifier in identifiers:
                row = connection.execute("SELECT paper_id, page, ordinal FROM evidence WHERE id=?", (identifier,)).fetchone()
                if row is None:
                    continue
                result[identifier] = [item[0] for item in connection.execute(
                    "SELECT id FROM evidence WHERE paper_id=? AND page=? AND ordinal IN (?,?) "
                    "AND role!='reference' ORDER BY ordinal", (row[0], row[1], row[2] - 1, row[2] + 1))]
            return result

    def ensure_vectors(self, force=False):
        with self.corpus_lock, self.lock, self.connect() as connection:
            if not force and self.embeddings.matches(self.index_metadata(connection)):
                return False
            connection.execute("BEGIN IMMEDIATE")
            self.rebuild_vectors(connection)
        return True

    def rebuild_vectors(self, connection):
        rows = connection.execute(
            "SELECT e.id, e.content, p.title FROM evidence e JOIN papers p ON p.id=e.paper_id ORDER BY e.id").fetchall()
        matrix, meta = self.embeddings.fit([f"{row['title']}\n{row['content']}" for row in rows])
        connection.execute("DELETE FROM vectors")
        connection.executemany("INSERT INTO vectors VALUES (?,?)", [
            (row["id"], np.asarray(vector, dtype="<f4").tobytes()) for row, vector in zip(rows, matrix, strict=True)])
        for key, value in [("embedding", dumps(meta)), ("updated_at", dumps(utc_now())), ("revision", uuid.uuid4().hex)]:
            if self.settings.storage_backend == "mysql":
                connection.execute("INSERT INTO index_meta VALUES (?,?) ON DUPLICATE KEY UPDATE meta_value=VALUES(meta_value)", (key, value))
            else:
                connection.execute("INSERT OR REPLACE INTO index_meta VALUES (?,?)", (key, value))

    def vector_search(self, query, paper_ids=None, limit=16):
        with self.lock, self.connect() as connection:
            meta = self.index_metadata(connection)
            if not meta or not meta.get("dimension"):
                return []
            vector = self.embeddings.query(query, meta)
            if not np.any(vector):
                return []
            params = []
            restriction = ""
            if paper_ids:
                restriction = f" AND e.paper_id IN ({','.join('?' for _ in paper_ids)})"
                params.extend(paper_ids)
            rows = connection.execute(
                "SELECT v.evidence_id, v.vector FROM vectors v JOIN evidence e ON e.id=v.evidence_id "
                "WHERE e.role != 'reference'" + restriction, params).fetchall()
            if not rows:
                return []
            matrix = np.vstack([np.frombuffer(row["vector"], dtype="<f4") for row in rows])
            if matrix.shape[1] != len(vector):
                raise ValueError("向量维度不匹配，请运行 reindex")
            scores = matrix @ vector
            threshold = 0.055 if meta["backend"] == "tfidf" else 0.30
            return [{"id": rows[i]["evidence_id"], "score": float(scores[i]), "channel": "vector"}
                    for i in np.argsort(-scores)[:limit] if scores[i] >= threshold]

    def lexical_search(self, query, paper_ids=None, limit=16):
        terms = query_terms(query)
        if not terms:
            return []
        if self.settings.storage_backend == "mysql":
            match = " ".join(terms)
            params = [match, match]
            restriction = ""
            if paper_ids:
                restriction = f" AND f.paper_id IN ({','.join('?' for _ in paper_ids)})"
                params.extend(paper_ids)
            with self.lock, self.connect() as connection:
                rows = connection.execute(
                    "SELECT f.evidence_id, MATCH(f.terms) AGAINST (? IN NATURAL LANGUAGE MODE) AS relevance "
                    "FROM evidence_fts f JOIN evidence e ON e.id=f.evidence_id WHERE "
                    "MATCH(f.terms) AGAINST (? IN NATURAL LANGUAGE MODE)>0 AND e.role!='reference'" + restriction +
                    " ORDER BY relevance DESC LIMIT ?", [*params, limit]).fetchall()
                return [{"id": row[0], "score": float(row[1]), "channel": "lexical"} for row in rows]
        # Only tokenizer output enters MATCH; user FTS syntax is never executed.
        match = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        params = [match]
        restriction = ""
        if paper_ids:
            restriction = f" AND f.paper_id IN ({','.join('?' for _ in paper_ids)})"
            params.extend(paper_ids)
        params.append(limit)
        with self.lock, self.connect() as connection:
            rows = connection.execute(
                "SELECT f.evidence_id, bm25(evidence_fts) AS rank FROM evidence_fts f "
                "JOIN evidence e ON e.id=f.evidence_id WHERE evidence_fts MATCH ? AND e.role!='reference' "
                + restriction + " ORDER BY rank LIMIT ?", params).fetchall()
            return [{"id": row[0], "score": -float(row[1]), "channel": "lexical"} for row in rows]

    def graph(self, paper_ids=None, limit=140):
        with self.lock, self.connect() as connection:
            restriction, params = "", []
            if paper_ids:
                restriction = f" WHERE paper_id IN ({','.join('?' for _ in paper_ids)})"
                params = list(paper_ids)
            nodes = [self.unpack(row) for row in connection.execute(
                "SELECT * FROM nodes" + restriction + " ORDER BY node_type='Paper' DESC, paper_id, id LIMIT ?", [*params, limit])]
            identifiers = {node["id"] for node in nodes}
            edges = [self.unpack(row) for row in connection.execute("SELECT * FROM edges" + restriction + " ORDER BY id", params)
                     if row["source"] in identifiers and row["target"] in identifiers]
            paths = [self.unpack(row) for row in connection.execute("SELECT * FROM trajectories" + restriction + " ORDER BY id", params)]
            total = connection.execute("SELECT count(*) FROM nodes" + restriction, params).fetchone()[0]
            return {"nodes": nodes, "edges": edges, "trajectories": paths, "truncated": total > len(nodes), "total_nodes": total}

    def record_run(self, result):
        with self.lock, self.connect() as connection:
            connection.execute("INSERT INTO runs VALUES (?,?,?)", (result["run_id"], utc_now(), dumps(result)))
            keep = [row[0] for row in connection.execute("SELECT id FROM runs ORDER BY created_at DESC, id DESC LIMIT 200")]
            connection.execute(f"DELETE FROM runs WHERE id NOT IN ({','.join('?' for _ in keep)})", keep)

    def get_run(self, run_id):
        with self.lock, self.connect() as connection:
            row = connection.execute("SELECT result FROM runs WHERE id=?", (run_id,)).fetchone()
            return json.loads(row[0]) if row else None
