"""Neo4j graph store: schema, writes, vector/fulltext search and graph queries.

Graph model
  (:Document {id, name, source})
  (:Chunk {id, index, text, embedding})-[:PART_OF]->(:Document)
  (:Chunk)-[:NEXT]->(:Chunk)
  (:Chunk)-[:MENTIONS]->(:Entity {key, name, type, description, embedding})
  (:Entity)-[:RELATED {type, description, weight, chunks}]->(:Entity)
  (:Entity)-[:IN_COMMUNITY]->(:Community {id, title, summary, findings, size, rank, embedding})
"""
from __future__ import annotations

import re
from typing import Any

from neo4j import GraphDatabase

from .config import Settings, settings as default_settings

VECTOR_INDEXES = {
    "chunk_embedding": "Chunk",
    "entity_embedding": "Entity",
    "community_embedding": "Community",
}


def entity_key(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s\-.&']", "", name.lower())).strip()


class GraphStore:
    def __init__(self, s: Settings = default_settings):
        self.s = s
        self.driver = GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password),
                                           notifications_min_severity="OFF")
        self.db = s.neo4j_database

    def close(self) -> None:
        self.driver.close()

    def verify(self) -> None:
        self.driver.verify_connectivity()

    # ---------- low level ----------
    def run(self, query: str, **params: Any) -> list[dict]:
        with self.driver.session(database=self.db) as session:
            return session.run(query, params).data()

    def run_read_only(self, query: str, **params: Any) -> list[dict]:
        """Executes in a READ transaction: Neo4j itself rejects any write."""
        with self.driver.session(database=self.db, default_access_mode="READ") as session:
            return session.execute_read(lambda tx: tx.run(query, params).data())

    # ---------- schema ----------
    def setup_schema(self, dim: int) -> None:
        stmts = [
            "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE",
            "CREATE CONSTRAINT community_id IF NOT EXISTS FOR (c:Community) REQUIRE c.id IS UNIQUE",
            "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)",
            "CREATE FULLTEXT INDEX entity_text IF NOT EXISTS FOR (e:Entity) ON EACH [e.name, e.description]",
        ]
        for name, label in VECTOR_INDEXES.items():
            stmts.append(
                f"CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (n:{label}) ON (n.embedding) "
                f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(dim)}, `vector.similarity_function`: 'cosine'}}}}"
            )
        for q in stmts:
            self.run(q)
        self.run("CALL db.awaitIndexes(120)")

    def reset(self) -> None:
        self.run("MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 5000 ROWS")

    # ---------- writes ----------
    def document_exists(self, doc_id: str) -> bool:
        return bool(self.run("MATCH (d:Document {id:$id}) RETURN d.id AS id", id=doc_id))

    def upsert_document(self, doc_id: str, name: str, source: str, chunks: list[dict]) -> None:
        self.run(
            """
            MERGE (d:Document {id:$id}) SET d.name=$name, d.source=$source, d.ingested_at=datetime()
            WITH d
            UNWIND $chunks AS c
            MERGE (ch:Chunk {id:c.id})
            SET ch.index=c.index, ch.text=c.text, ch.doc_name=$name
            MERGE (ch)-[:PART_OF]->(d)
            WITH ch, c CALL db.create.setNodeVectorProperty(ch, 'embedding', c.embedding)
            """,
            id=doc_id, name=name, source=source, chunks=chunks,
        )
        self.run(
            """
            MATCH (d:Document {id:$id})<-[:PART_OF]-(c:Chunk)
            WITH c ORDER BY c.index
            WITH collect(c) AS cs
            UNWIND range(0, size(cs)-2) AS i
            WITH cs[i] AS a, cs[i+1] AS b
            MERGE (a)-[:NEXT]->(b)
            """,
            id=doc_id,
        )

    def upsert_extraction(self, chunk_id: str, entities: list[dict], relations: list[dict]) -> None:
        self.run(
            """
            MATCH (ch:Chunk {id:$chunk_id})
            UNWIND $entities AS e
            MERGE (n:Entity {key:e.key})
            ON CREATE SET n.name=e.name, n.type=e.type, n.description=e.description, n.mentions=0
            ON MATCH SET
              n.type = CASE WHEN n.type IS NULL OR n.type IN ['Unknown', 'Other'] THEN e.type ELSE n.type END,
              n.description = CASE
                 WHEN e.description = '' OR n.description CONTAINS e.description THEN n.description
                 WHEN n.description IS NULL OR n.description = '' THEN e.description
                 WHEN size(n.description) < 1200 THEN n.description + ' ' + e.description
                 ELSE n.description END
            SET n.mentions = n.mentions + 1, n.needs_embedding = true
            MERGE (ch)-[:MENTIONS]->(n)
            """,
            chunk_id=chunk_id, entities=entities,
        )
        self.run(
            """
            UNWIND $relations AS r
            MATCH (a:Entity {key:r.source}), (b:Entity {key:r.target})
            MERGE (a)-[rel:RELATED {type:r.type}]->(b)
            ON CREATE SET rel.description=r.description, rel.weight=r.strength, rel.chunks=[$chunk_id]
            ON MATCH SET rel.weight = rel.weight + r.strength,
                         rel.chunks = CASE WHEN $chunk_id IN rel.chunks THEN rel.chunks ELSE rel.chunks + $chunk_id END,
                         rel.description = CASE WHEN rel.description CONTAINS r.description OR size(rel.description) > 800
                                                THEN rel.description ELSE rel.description + ' ' + r.description END
            """,
            chunk_id=chunk_id, relations=relations,
        )

    def entities_needing_embedding(self, limit: int = 256) -> list[dict]:
        return self.run(
            "MATCH (e:Entity) WHERE e.needs_embedding = true RETURN e.key AS key, e.name AS name, "
            "e.type AS type, coalesce(e.description,'') AS description LIMIT $limit",
            limit=limit,
        )

    def set_entity_embeddings(self, rows: list[dict]) -> None:
        self.run(
            """
            UNWIND $rows AS r MATCH (e:Entity {key:r.key})
            CALL db.create.setNodeVectorProperty(e, 'embedding', r.embedding)
            SET e.needs_embedding = false
            """,
            rows=rows,
        )

    # ---------- communities ----------
    def entity_graph(self) -> tuple[list[dict], list[dict]]:
        nodes = self.run("MATCH (e:Entity) RETURN e.key AS key, e.mentions AS mentions")
        edges = self.run(
            "MATCH (a:Entity)-[r:RELATED]->(b:Entity) RETURN a.key AS source, b.key AS target, sum(r.weight) AS weight"
        )
        return nodes, edges

    def clear_communities(self) -> None:
        self.run("MATCH (c:Community) DETACH DELETE c")

    def community_material(self, keys: list[str], max_rels: int = 40) -> dict:
        ents = self.run(
            "MATCH (e:Entity) WHERE e.key IN $keys RETURN e.name AS name, e.type AS type, "
            "left(coalesce(e.description,''), 300) AS description ORDER BY e.mentions DESC LIMIT 30",
            keys=keys,
        )
        rels = self.run(
            "MATCH (a:Entity)-[r:RELATED]->(b:Entity) WHERE a.key IN $keys AND b.key IN $keys "
            "RETURN a.name AS source, r.type AS type, b.name AS target, left(coalesce(r.description,''),200) AS description "
            "ORDER BY r.weight DESC LIMIT $max_rels",
            keys=keys, max_rels=max_rels,
        )
        return {"entities": ents, "relations": rels}

    def save_community(self, cid: str, keys: list[str], report: dict, embedding: list[float], rank: float) -> None:
        self.run(
            """
            MERGE (c:Community {id:$id})
            SET c.title=$title, c.summary=$summary, c.findings=$findings, c.size=size($keys), c.rank=$rank
            WITH c CALL db.create.setNodeVectorProperty(c, 'embedding', $embedding)
            WITH c UNWIND $keys AS k MATCH (e:Entity {key:k}) MERGE (e)-[:IN_COMMUNITY]->(c)
            """,
            id=cid, keys=keys, title=report.get("title", cid), summary=report.get("summary", ""),
            findings=[str(f) for f in report.get("findings", [])][:8], embedding=embedding, rank=rank,
        )

    # ---------- retrieval ----------
    def vector_search(self, index: str, vector: list[float], k: int = 8) -> list[dict]:
        label = VECTOR_INDEXES[index]
        projections = {
            "Chunk": "node.id AS id, node.text AS text, node.doc_name AS doc",
            "Entity": "node.key AS key, node.name AS name, node.type AS type, node.description AS description",
            "Community": "node.id AS id, node.title AS title, node.summary AS summary, node.findings AS findings",
        }[label]
        return self.run(
            f"CALL db.index.vector.queryNodes($index, $k, $vector) YIELD node, score RETURN {projections}, score",
            index=index, k=k, vector=vector,
        )

    def fulltext_entities(self, text: str, k: int = 5) -> list[dict]:
        terms = [t for t in re.findall(r"[A-Za-z0-9][\w\-]{2,}", text)]
        if not terms:
            return []
        lucene = " OR ".join(f'"{t}"' for t in terms[:20])
        return self.run(
            "CALL db.index.fulltext.queryNodes('entity_text', $q) YIELD node, score "
            "RETURN node.key AS key, node.name AS name, node.type AS type, node.description AS description, score "
            "LIMIT $k",
            q=lucene, k=k,
        )

    def neighborhood(self, keys: list[str], limit: int = 50) -> list[dict]:
        return self.run(
            """
            MATCH (a:Entity)-[r:RELATED]-(b:Entity) WHERE a.key IN $keys
            WITH DISTINCT r, startNode(r) AS s, endNode(r) AS t
            RETURN s.key AS source_key, s.name AS source, s.type AS source_type,
                   r.type AS type, coalesce(r.description,'') AS description, r.weight AS weight,
                   t.key AS target_key, t.name AS target, t.type AS target_type
            ORDER BY r.weight DESC LIMIT $limit
            """,
            keys=keys, limit=limit,
        )

    def chunks_for_entities(self, keys: list[str], limit: int = 10) -> list[dict]:
        return self.run(
            """
            MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE e.key IN $keys
            WITH c, count(DISTINCT e) AS hits ORDER BY hits DESC LIMIT $limit
            RETURN c.id AS id, c.text AS text, c.doc_name AS doc, hits
            """,
            keys=keys, limit=limit,
        )

    def communities_for_entities(self, keys: list[str], limit: int = 3) -> list[dict]:
        return self.run(
            """
            MATCH (e:Entity)-[:IN_COMMUNITY]->(c:Community) WHERE e.key IN $keys
            WITH c, count(e) AS hits ORDER BY hits DESC, c.rank DESC LIMIT $limit
            RETURN c.id AS id, c.title AS title, c.summary AS summary, c.findings AS findings
            """,
            keys=keys, limit=limit,
        )

    def stats(self) -> dict:
        row = self.run(
            """
            CALL () { MATCH (d:Document) RETURN count(d) AS documents }
            CALL () { MATCH (c:Chunk) RETURN count(c) AS chunks }
            CALL () { MATCH (e:Entity) RETURN count(e) AS entities }
            CALL () { MATCH ()-[r:RELATED]->() RETURN count(r) AS relations }
            CALL () { MATCH (c:Community) RETURN count(c) AS communities }
            RETURN documents, chunks, entities, relations, communities
            """
        )[0]
        row["documents_list"] = self.run("MATCH (d:Document) RETURN d.name AS name, d.id AS id ORDER BY d.ingested_at DESC")
        row["entity_types"] = self.run(
            "MATCH (e:Entity) RETURN e.type AS type, count(*) AS count ORDER BY count DESC LIMIT 12"
        )
        return row

    def graph_view(self, limit: int = 150, focus: str | None = None, hops: int = 1) -> dict:
        if focus:
            rows = self.run(
                f"""
                MATCH (f:Entity) WHERE f.key = $key OR toLower(f.name) CONTAINS $key
                WITH f LIMIT 3
                MATCH p=(f)-[:RELATED*1..{max(1, min(hops, 3))}]-(:Entity)
                UNWIND relationships(p) AS r
                WITH DISTINCT r LIMIT $limit
                WITH startNode(r) AS s, r, endNode(r) AS t
                RETURN {_GRAPH_RETURN}
                """,
                key=entity_key(focus), limit=limit,
            )
        else:
            rows = self.run(
                f"""
                MATCH (s:Entity)-[r:RELATED]->(t:Entity)
                WITH s, r, t ORDER BY r.weight DESC, s.mentions + t.mentions DESC LIMIT $limit
                RETURN {_GRAPH_RETURN}
                """,
                limit=limit,
            )
        return _rows_to_graph(rows)

    def schema_text(self) -> str:
        types = [r["type"] for r in self.run("MATCH (e:Entity) RETURN DISTINCT e.type AS type LIMIT 40")]
        rels = [r["type"] for r in self.run("MATCH ()-[r:RELATED]->() RETURN DISTINCT r.type AS type LIMIT 60")]
        return (
            "Nodes:\n"
            "  (:Document {id, name})\n"
            "  (:Chunk {id, index, text, doc_name})\n"
            "  (:Entity {key, name, type, description, mentions})  -- key is lower-case name\n"
            "  (:Community {id, title, summary, findings, size})\n"
            "Relationships:\n"
            "  (:Chunk)-[:PART_OF]->(:Document), (:Chunk)-[:NEXT]->(:Chunk), (:Chunk)-[:MENTIONS]->(:Entity)\n"
            "  (:Entity)-[:RELATED {type, description, weight}]->(:Entity)\n"
            "  (:Entity)-[:IN_COMMUNITY]->(:Community)\n"
            f"Entity.type values: {', '.join(t for t in types if t)}\n"
            f"RELATED.type values: {', '.join(t for t in rels if t)}\n"
        )


_NODE_MAP = "{{key:{v}.key, name:{v}.name, type:{v}.type, description:left(coalesce({v}.description,''),300), mentions:{v}.mentions}}"
_GRAPH_RETURN = (
    _NODE_MAP.format(v="s") + " AS s, "
    "{type:r.type, description:left(coalesce(r.description,''),300), weight:r.weight} AS r, "
    + _NODE_MAP.format(v="t") + " AS t"
)


def _rows_to_graph(rows: list[dict]) -> dict:
    nodes: dict[str, dict] = {}
    edges = []
    for row in rows:
        s, r, t = row["s"], row["r"], row["t"]
        for n in (s, t):
            nodes.setdefault(n["key"], {"id": n["key"], "label": n["name"], "type": n["type"],
                                        "description": n["description"], "mentions": n["mentions"] or 1})
        edges.append({"from": s["key"], "to": t["key"], "label": r["type"],
                      "description": r["description"], "weight": r["weight"]})
    return {"nodes": list(nodes.values()), "edges": edges}
