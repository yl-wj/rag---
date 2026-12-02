"""MySQL persistence with the small DB-API interface used by ScienceStore."""

import pymysql


MYSQL_SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
 id VARCHAR(96) PRIMARY KEY, source_name VARCHAR(1024) NOT NULL, title TEXT NOT NULL,
 kind VARCHAR(40) NOT NULL, sha256 CHAR(64) NOT NULL UNIQUE, page_count INT NOT NULL,
 metadata LONGTEXT NOT NULL, imported_at VARCHAR(40) NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
CREATE TABLE IF NOT EXISTS evidence (
 id VARCHAR(96) PRIMARY KEY, paper_id VARCHAR(96) NOT NULL,
 ordinal INT NOT NULL, page INT NOT NULL, section TEXT NOT NULL,
 content LONGTEXT NOT NULL, role VARCHAR(40) NOT NULL, figures TEXT NOT NULL, tables TEXT NOT NULL,
 INDEX evidence_paper (paper_id, ordinal),
 FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
CREATE TABLE IF NOT EXISTS nodes (
 id VARCHAR(96) PRIMARY KEY, paper_id VARCHAR(96) NOT NULL,
 label TEXT NOT NULL, node_type VARCHAR(40) NOT NULL, concept_key VARCHAR(96) NOT NULL,
 properties LONGTEXT NOT NULL, INDEX nodes_concept (concept_key),
 FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
CREATE TABLE IF NOT EXISTS edges (
 id VARCHAR(96) PRIMARY KEY, paper_id VARCHAR(96) NOT NULL,
 source VARCHAR(96) NOT NULL, target VARCHAR(96) NOT NULL,
 relation VARCHAR(96) NOT NULL, evidence_ids LONGTEXT NOT NULL, status VARCHAR(40) NOT NULL,
 properties LONGTEXT NOT NULL,
 FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE,
 FOREIGN KEY (source) REFERENCES nodes(id) ON DELETE CASCADE,
 FOREIGN KEY (target) REFERENCES nodes(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
CREATE TABLE IF NOT EXISTS trajectories (
 id VARCHAR(96) PRIMARY KEY, paper_id VARCHAR(96) NOT NULL,
 schema_name VARCHAR(40) NOT NULL, statement TEXT NOT NULL, status VARCHAR(40) NOT NULL,
 roles LONGTEXT NOT NULL, node_ids LONGTEXT NOT NULL, edge_ids LONGTEXT NOT NULL,
 evidence_ids LONGTEXT NOT NULL, gaps LONGTEXT NOT NULL, conditions LONGTEXT NOT NULL,
 FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
CREATE TABLE IF NOT EXISTS vectors (
 evidence_id VARCHAR(96) PRIMARY KEY, vector LONGBLOB NOT NULL,
 FOREIGN KEY (evidence_id) REFERENCES evidence(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
CREATE TABLE IF NOT EXISTS index_meta (meta_key VARCHAR(96) PRIMARY KEY, meta_value LONGTEXT NOT NULL)
 ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
CREATE TABLE IF NOT EXISTS runs (
 id VARCHAR(96) PRIMARY KEY, created_at VARCHAR(40) NOT NULL, result LONGTEXT NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
CREATE TABLE IF NOT EXISTS evidence_fts (
 evidence_id VARCHAR(96) PRIMARY KEY, paper_id VARCHAR(96) NOT NULL, terms LONGTEXT NOT NULL,
 INDEX fts_paper (paper_id), FULLTEXT INDEX fts_terms (terms)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
CREATE TABLE IF NOT EXISTS paper_assets (
 id VARCHAR(128) PRIMARY KEY, paper_id VARCHAR(96) NOT NULL,
 kind VARCHAR(32) NOT NULL, label VARCHAR(128) NOT NULL, page INT NOT NULL DEFAULT 0,
 caption LONGTEXT NOT NULL, image_path VARCHAR(1024) NOT NULL,
 image_function VARCHAR(256) NOT NULL, contains_microscopy INT NOT NULL DEFAULT 0,
 vlm_summary LONGTEXT NOT NULL, metadata LONGTEXT NOT NULL, sha256 VARCHAR(64) NOT NULL,
 INDEX assets_paper (paper_id, kind),
 FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
CREATE TABLE IF NOT EXISTS evidence_assets (
 evidence_id VARCHAR(96) NOT NULL, asset_id VARCHAR(128) NOT NULL,
 relation_type VARCHAR(32) NOT NULL,
 PRIMARY KEY (evidence_id, asset_id),
 INDEX ea_asset (asset_id),
 FOREIGN KEY (evidence_id) REFERENCES evidence(id) ON DELETE CASCADE,
 FOREIGN KEY (asset_id) REFERENCES paper_assets(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
"""


class Row(dict):
    def __getitem__(self, key):
        return tuple(self.values())[key] if isinstance(key, int) else super().__getitem__(key)


class Result:
    def __init__(self, rows=()):
        self.rows = [Row(row) for row in rows]

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows

    def __iter__(self):
        return iter(self.rows)


def connect_mysql(settings):
    return pymysql.connect(host=settings.mysql_host, port=settings.mysql_port,
                           user=settings.mysql_user, password=settings.mysql_password,
                           database=settings.mysql_database, charset="utf8mb4", binary_prefix=True,
                           autocommit=False, connect_timeout=5, read_timeout=90, write_timeout=90,
                           cursorclass=pymysql.cursors.DictCursor)


class MySQLSession:
    def __init__(self, settings):
        self.connection = connect_mysql(settings)

    def execute(self, sql, parameters=()):
        if sql == "BEGIN IMMEDIATE":
            self.connection.begin()
            return Result()
        with self.connection.cursor() as cursor:
            cursor.execute(sql.replace("?", "%s"), parameters)
            return Result(cursor.fetchall() if cursor.description else ())

    def executemany(self, sql, rows):
        if rows:
            with self.connection.cursor() as cursor:
                cursor.executemany(sql.replace("?", "%s"), rows)

    def executescript(self, script):
        for sql in script.split(";"):
            if sql.strip():
                self.execute(sql)

    def commit(self):
        self.connection.commit()

    def rollback(self):
        self.connection.rollback()

    def close(self):
        self.connection.close()
