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
CREATE TABLE IF NOT EXISTS paper_assets (
    id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, label TEXT NOT NULL, page INTEGER NOT NULL DEFAULT 0,
    caption TEXT NOT NULL, image_path TEXT NOT NULL,
    image_function TEXT NOT NULL, contains_microscopy INTEGER NOT NULL DEFAULT 0,
    vlm_summary TEXT NOT NULL, metadata TEXT NOT NULL, sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS assets_paper ON paper_assets(paper_id, kind);
CREATE TABLE IF NOT EXISTS evidence_assets (
    evidence_id TEXT NOT NULL REFERENCES evidence(id) ON DELETE CASCADE,
    asset_id TEXT NOT NULL REFERENCES paper_assets(id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL,
    PRIMARY KEY (evidence_id, asset_id)
);
CREATE INDEX IF NOT EXISTS ea_asset ON evidence_assets(asset_id);
"""


class ScienceStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.RLock()
        self.corpus_lock = threading.Lock()
        self.embeddings = EmbeddingIndex(settings)
        self._vector_cache = None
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
            if key in value and isinstance(value[key], str):
                value[key] = json.loads(value[key])
        if "contains_microscopy" in value:
            value["contains_microscopy"] = bool(value["contains_microscopy"])
        return value

    def stats(self):
        with self.lock, self.connect() as connection:
            result = {name: connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for name, table in [
                ("papers", "papers"), ("evidence", "evidence"), ("vectors", "vectors"),
                ("nodes", "nodes"), ("edges", "edges"), ("trajectories", "trajectories"),
                ("assets", "paper_assets"),
            ]}
            domain_counts = {}
            for row in connection.execute("SELECT metadata FROM papers"):
                meta_obj = json.loads(row[0]) if row[0] else {}
                dom_id = meta_obj.get("domain_id") or "general"
                dom_name = meta_obj.get("domain_name_zh") or meta_obj.get("domain_name") or dom_id
                entry = domain_counts.setdefault(dom_id, {"domain_id": dom_id, "name": dom_name, "count": 0})
                entry["count"] += 1
            domains = sorted(domain_counts.values(), key=lambda item: (-item["count"], item["domain_id"]))
            row = connection.execute("SELECT meta_value FROM index_meta WHERE meta_key='embedding'").fetchone()
            meta = json.loads(row[0]) if row else {}
            result.update({"embedding_backend": meta.get("backend", self.settings.embedding_backend),
                           "vector_dimension": meta.get("dimension", 0), "generation_available": self.settings.generation_available,
                           "vlm_available": self.settings.vlm_available,
                           "vlm_model": self.settings.vlm_model or ("auto(server Qwen)" if self.settings.vlm_available else ""),
                           "schema_primary": "MARS",
                           "max_papers": self.settings.max_papers,
                           "domains": domains,
                           "tool_budget": self.settings.tool_budget, "storage_backend": self.settings.storage_backend,
                           "storage": "MySQL / vector BLOB + fulltext / MARS graph + assets" if self.settings.storage_backend == "mysql" else "SQLite / exact cosine + FTS5 / MARS graph + assets"})
            return result

    def list_papers(self, domain_id=None):
        with self.lock, self.connect() as connection:
            items = [self.unpack(row) for row in connection.execute(
                "SELECT p.*, "
                "(SELECT count(*) FROM evidence e WHERE e.paper_id=p.id) AS evidence_count, "
                "(SELECT count(*) FROM paper_assets a WHERE a.paper_id=p.id) AS asset_count, "
                "(SELECT count(*) FROM trajectories t WHERE t.paper_id=p.id) AS trajectory_count "
                "FROM papers p ORDER BY imported_at, id")]
            if domain_id:
                items = [item for item in items if (item.get("metadata", {}).get("domain_id") or "general") == domain_id]
            return items

    def list_assets(self, paper_id=None, kind=None, limit=200):
        with self.lock, self.connect() as connection:
            clauses, params = [], []
            if paper_id:
                clauses.append("paper_id=?")
                params.append(paper_id)
            if kind:
                clauses.append("kind=?")
                params.append(kind)
            where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
            rows = connection.execute(
                "SELECT * FROM paper_assets" + where + " ORDER BY paper_id, page, id LIMIT ?",
                [*params, limit],
            ).fetchall()
            return [self.unpack(row) for row in rows]

    def get_assets(self, asset_ids: list[str]):
        if not asset_ids:
            return []
        with self.lock, self.connect() as connection:
            rows = connection.execute(
                "SELECT a.*, p.title AS paper_title, p.metadata AS paper_metadata "
                "FROM paper_assets a JOIN papers p ON p.id=a.paper_id "
                f"WHERE a.id IN ({','.join('?' for _ in asset_ids)})",
                asset_ids,
            ).fetchall()
            found = {row["id"]: self.unpack(row) for row in rows}
            return [found[aid] for aid in asset_ids if aid in found]

    def get_assets_for_evidence(self, evidence_ids: list[str]):
        if not evidence_ids:
            return {}, []
        with self.lock, self.connect() as connection:
            rows = connection.execute(
                "SELECT ea.evidence_id, ea.relation_type, a.*, p.title AS paper_title, p.metadata AS paper_metadata "
                "FROM evidence_assets ea "
                "JOIN paper_assets a ON a.id=ea.asset_id "
                "JOIN papers p ON p.id=a.paper_id "
                f"WHERE ea.evidence_id IN ({','.join('?' for _ in evidence_ids)}) "
                "ORDER BY a.paper_id, a.page, a.id",
                evidence_ids,
            ).fetchall()
            by_evidence = {}
            unique = {}
            for row in rows:
                item = self.unpack(row)
                eid = item.pop("evidence_id")
                by_evidence.setdefault(eid, []).append(item)
                unique[item["id"]] = item
            return by_evidence, list(unique.values())

    def search_assets(self, query, paper_ids=None, limit=8):
        terms = query_terms(query)
        if not terms:
            return []
        with self.lock, self.connect() as connection:
            params, restriction = [], ""
            if paper_ids:
                restriction = f" WHERE a.paper_id IN ({','.join('?' for _ in paper_ids)})"
                params.extend(paper_ids)
            rows = connection.execute(
                "SELECT a.*, p.title AS paper_title, p.metadata AS paper_metadata "
                "FROM paper_assets a JOIN papers p ON p.id=a.paper_id" + restriction,
                params,
            ).fetchall()
        term_set = set(terms)
        scored = []
        for row in rows:
            item = self.unpack(row)
            haystack = f"{item['label']} {item['caption']} {item['image_function']} {item.get('vlm_summary', '')} {item.get('paper_title', '')}".lower()
            hits = sum(1 for t in term_set if not t.startswith("concept_") and t in haystack)
            if hits:
                bonus = 1.5 if item.get("contains_microscopy") and any(w in haystack for w in ("sem", "tem", "microscop", "morpholog")) else 0.0
                scored.append((hits + bonus, item))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
        return [item for _, item in scored[:limit]]

    def update_asset_vlm_summary(self, asset_id: str, summary: str):
        with self.lock, self.connect() as connection:
            connection.execute("UPDATE paper_assets SET vlm_summary=? WHERE id=?", (summary, asset_id))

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
        self._vector_cache = None

    def _load_vector_cache(self, connection):
        rev_row = connection.execute("SELECT meta_value FROM index_meta WHERE meta_key='revision'").fetchone()
        revision = rev_row[0] if rev_row else "initial"
        if self._vector_cache and self._vector_cache["revision"] == revision:
            return self._vector_cache
        rows = connection.execute(
            "SELECT v.evidence_id, e.paper_id, v.vector FROM vectors v JOIN evidence e ON e.id=v.evidence_id "
            "WHERE e.role != 'reference' ORDER BY v.evidence_id").fetchall()
        if not rows:
            cache = {"revision": revision, "ids": [], "paper_ids": [], "matrix": np.empty((0, 0), dtype=np.float32)}
        else:
            cache = {
                "revision": revision,
                "ids": [row["evidence_id"] for row in rows],
                "paper_ids": [row["paper_id"] for row in rows],
                "matrix": np.vstack([np.frombuffer(row["vector"], dtype="<f4") for row in rows]),
            }
        self._vector_cache = cache
        return cache

    def vector_search(self, query, paper_ids=None, limit=16):
        with self.lock, self.connect() as connection:
            meta = self.index_metadata(connection)
            if not meta or not meta.get("dimension"):
                return []
            vector = self.embeddings.query(query, meta)
            if not np.any(vector):
                return []
            cache = self._load_vector_cache(connection)
            if not cache["ids"]:
                return []
            matrix = cache["matrix"]
            if matrix.shape[1] != len(vector):
                raise ValueError("向量维度不匹配，请运行 reindex")
            if paper_ids:
                allowed = set(paper_ids)
                indices = [i for i, pid in enumerate(cache["paper_ids"]) if pid in allowed]
                if not indices:
                    return []
                sub_matrix = matrix[indices]
                scores = sub_matrix @ vector
                threshold = 0.055 if meta["backend"] == "tfidf" else 0.30
                return [{"id": cache["ids"][indices[i]], "score": float(scores[i]), "channel": "vector"}
                        for i in np.argsort(-scores)[:limit] if scores[i] >= threshold]
            scores = matrix @ vector
            threshold = 0.055 if meta["backend"] == "tfidf" else 0.30
            return [{"id": cache["ids"][i], "score": float(scores[i]), "channel": "vector"}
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

    def graph(self, paper_ids=None, limit=140, trajectory_limit=80):
        with self.lock, self.connect() as connection:
            restriction, params = "", []
            if paper_ids:
                restriction = f" WHERE paper_id IN ({','.join('?' for _ in paper_ids)})"
                params = list(paper_ids)
            total_paths = connection.execute("SELECT count(*) FROM trajectories" + restriction, params).fetchone()[0]
            if trajectory_limit:
                paths = [self.unpack(row) for row in connection.execute(
                    "SELECT * FROM trajectories" + restriction + " ORDER BY id LIMIT ?", [*params, trajectory_limit])]
            else:
                paths = [self.unpack(row) for row in connection.execute(
                    "SELECT * FROM trajectories" + restriction + " ORDER BY id", params)]
            path_node_ids = list(dict.fromkeys(nid for path in paths for nid in path["node_ids"]))
            nodes_by_id = {}
            if path_node_ids:
                for start in range(0, len(path_node_ids), 200):
                    chunk = path_node_ids[start:start + 200]
                    for row in connection.execute(f"SELECT * FROM nodes WHERE id IN ({','.join('?' for _ in chunk)})", chunk):
                        unpacked = self.unpack(row)
                        nodes_by_id[unpacked["id"]] = unpacked
            remaining = max(0, limit - len(nodes_by_id))
            if remaining or not nodes_by_id:
                for row in connection.execute(
                    "SELECT * FROM nodes" + restriction + " ORDER BY node_type='Paper' DESC, paper_id, id LIMIT ?",
                    [*params, max(limit, remaining)],
                ):
                    unpacked = self.unpack(row)
                    if unpacked["id"] not in nodes_by_id and len(nodes_by_id) < max(limit, len(path_node_ids)):
                        nodes_by_id[unpacked["id"]] = unpacked
            nodes = list(nodes_by_id.values())
            identifiers = set(nodes_by_id)
            edges = [self.unpack(row) for row in connection.execute("SELECT * FROM edges" + restriction + " ORDER BY id", params)
                     if row["source"] in identifiers and row["target"] in identifiers]
            total = connection.execute("SELECT count(*) FROM nodes" + restriction, params).fetchone()[0]
            return {"nodes": nodes, "edges": edges, "trajectories": paths,
                    "truncated": total > len(nodes) or total_paths > len(paths),
                    "total_nodes": total, "total_trajectories": total_paths}

    def record_run(self, result):
        with self.lock, self.connect() as connection:
            connection.execute("INSERT INTO runs VALUES (?,?,?)", (result["run_id"], utc_now(), dumps(result)))
            keep = [row[0] for row in connection.execute("SELECT id FROM runs ORDER BY created_at DESC, id DESC LIMIT 200")]
            connection.execute(f"DELETE FROM runs WHERE id NOT IN ({','.join('?' for _ in keep)})", keep)

    def get_run(self, run_id):
        with self.lock, self.connect() as connection:
            row = connection.execute("SELECT result FROM runs WHERE id=?", (run_id,)).fetchone()
            return json.loads(row[0]) if row else None
