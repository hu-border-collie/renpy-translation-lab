"""Parent result database for a frozen SugarCube Batch package."""

from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3

from execution.sync_run_contracts import RunStatus, payload_sha256
from foundation import atomic_io


class BatchResultStore:
    """Persist validated winners and expose the checked SugarCube export contract."""

    def __init__(self, manifest, state_dir, *, output_lock_dir):
        self.manifest = manifest
        self.run_id = manifest["manifest_sha256"]
        self.run_dir = state_dir.resolve()
        self.output_lock_dir = Path(output_lock_dir)
        self.database = self.resolve_artifact_path("results.sqlite3")
        self.expected = {item for part in manifest["parts"] for req in part["requests"]
                         for item in req["expected_ids"]}

    @contextmanager
    def connect(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database)) as con, con:
            con.row_factory = sqlite3.Row
            con.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS parent (digest TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS winners (
                    item_id TEXT PRIMARY KEY, translation_payload_json TEXT NOT NULL,
                    translation_digest TEXT NOT NULL, shard TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS imports (
                    shard TEXT PRIMARY KEY, raw_sha256 TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS recovery_imports (
                    receipt TEXT PRIMARY KEY, relative_path TEXT, sha256 TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    kind TEXT PRIMARY KEY, relative_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL, schema_version INTEGER NOT NULL
                );
            """)
            con.execute("INSERT INTO parent SELECT ? WHERE NOT EXISTS (SELECT 1 FROM parent)", (self.run_id,))
            if [row[0] for row in con.execute("SELECT digest FROM parent")] != [self.run_id]:
                raise ValueError("SugarCube Batch result database belongs to another manifest.")
            yield con

    def resolve_artifact_path(self, relative_path):
        path = (self.run_dir / relative_path).resolve()
        if not path.is_relative_to(self.run_dir) or path == self.run_dir:
            raise ValueError("Invalid SugarCube Batch artifact path.")
        return path

    def record_part(self, part, digest, winners, *, receipt=None, raw_path=None):
        """Commit a part's validated rows and its raw receipt as one transaction."""
        expected = {item for request in part["requests"] for item in request["expected_ids"]}
        self._record(part["file"], expected, digest, winners, receipt=receipt, raw_path=raw_path)

    def record_sync(self, run_id, expected, digest, winners, path):
        """Keep the verified Sync projection alongside the original Batch receipts."""
        receipt = "sync/" + run_id
        self._record(receipt, expected, digest, winners, receipt=receipt, raw_path=path)

    def _record(self, shard, expected, digest, winners, *, receipt, raw_path):
        if not winners.keys() <= expected <= self.expected or (winners and not digest):
            raise ValueError("SugarCube Batch result contains a non-target ID.")
        relative = None if raw_path is None else raw_path.resolve().relative_to(self.run_dir).as_posix()
        digest = digest or ""
        with self.connect() as con:
            if receipt is None:
                saved = con.execute("SELECT raw_sha256 FROM imports WHERE shard=?", (shard,)).fetchone()
                expected_receipt = (digest,)
            else:
                saved = con.execute("SELECT sha256, relative_path FROM recovery_imports WHERE receipt=?",
                                    (receipt,)).fetchone()
                expected_receipt = (digest, relative)
            if saved is not None:
                if tuple(saved) != expected_receipt:
                    raise ValueError("SugarCube Batch imported raw results changed.")
                return
            from quality_review.translation_plan import canonical_json

            con.executemany("INSERT INTO winners VALUES (?, ?, ?, ?) ON CONFLICT(item_id) DO NOTHING", (
                (item, canonical_json(text), payload_sha256(text), receipt or shard) for item, text in winners.items()
            ))
            if receipt is None:
                con.execute("INSERT INTO imports VALUES (?, ?)", (shard, digest))
            else:
                con.execute("INSERT INTO recovery_imports VALUES (?, ?, ?)", (receipt, relative, digest))

    def receipts(self):
        """Read durable collection markers without creating state on local status."""
        if not self.database.is_file():
            return {}, {}
        with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)) as con:
            tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "imports" not in tables:
                return {}, {}
            if [row[0] for row in con.execute("SELECT digest FROM parent")] != [self.run_id]:
                raise ValueError("SugarCube Batch result database belongs to another manifest.")
            originals = dict(con.execute("SELECT shard, raw_sha256 FROM imports"))
            retries = {key: (relative, digest) for key, relative, digest in con.execute(
                "SELECT receipt, relative_path, sha256 FROM recovery_imports"
            )} if "recovery_imports" in tables else {}
            return originals, retries

    def list_item_results(self):
        if not self.database.is_file():
            return []
        with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)) as con:
            con.row_factory = sqlite3.Row
            if not con.execute("SELECT 1 FROM sqlite_master WHERE name='parent'").fetchone():
                return []
            if [row[0] for row in con.execute("SELECT digest FROM parent")] != [self.run_id]:
                raise ValueError("SugarCube Batch result database belongs to another manifest.")
            return [dict(row) for row in con.execute("SELECT * FROM winners ORDER BY item_id")]

    def build_snapshot(self):
        return {"progress": {"items": {"expected": len(self.expected)}}}

    def get_run(self):
        complete = bool(self.expected) and {row["item_id"] for row in self.list_item_results()} == self.expected
        return {"status": (RunStatus.COMPLETED if complete else RunStatus.RUNNING).value}

    def get_plan(self, *, verify_hash=False):
        plan = self.manifest["plan"]
        if verify_hash:
            from quality_review.translation_plan import validate_plan_fingerprint

            validate_plan_fingerprint(plan)
        return {"plan": plan, "payload_sha256": self.run_id}

    def verify_integrity(self):
        receipts, recoveries = self.receipts()
        parts = {part["file"] for part in self.manifest["parts"]}
        for shard, digest in receipts.items():
            if shard not in parts:
                return ["unexpected_part_receipt"]
            raw = self.resolve_artifact_path(Path(shard).stem + "/results.jsonl")
            if digest and (not raw.is_file() or atomic_io.file_sha256(raw) != digest):
                return ["invalid_raw_receipt"]
        if receipts.keys() != parts and self.get_run()["status"] == RunStatus.COMPLETED.value:
            return ["missing_part_receipt"]
        for relative, digest in recoveries.values():
            if digest:
                if relative is None:
                    return ["missing_recovery_receipt"]
                raw = self.resolve_artifact_path(relative)
                if not raw.is_file() or atomic_io.file_sha256(raw) != digest:
                    return ["invalid_recovery_receipt"]
        receipts_with_results = {key for key, digest in receipts.items() if digest} | {
            key for key, (_, digest) in recoveries.items() if digest
        }
        if any(row["shard"] not in receipts_with_results for row in self.list_item_results()):
            return ["missing_winner_receipt"]
        return []

    def get_artifact(self, *, kind):
        if not self.database.is_file():
            return None
        with self.connect() as con:
            row = con.execute("SELECT * FROM artifacts WHERE kind=?", (kind,)).fetchone()
            return dict(row) if row else None

    def put_artifact(self, *, kind, relative_path, sha256_digest, schema_version):
        with self.connect() as con:
            con.execute("INSERT OR REPLACE INTO artifacts VALUES (?, ?, ?, ?)",
                        (kind, relative_path, sha256_digest, schema_version))

    def delete_artifact(self, *, kind):
        with self.connect() as con:
            con.execute("DELETE FROM artifacts WHERE kind=?", (kind,))

    def publish_complete_results(self):
        """Materialize a digest-bound parent artifact only at full coverage."""
        if self.get_run()["status"] != RunStatus.COMPLETED.value or self.get_artifact(kind="results_jsonl"):
            return
        path = self.resolve_artifact_path("results.jsonl")
        atomic_io.atomic_write_jsonl(path, self.list_item_results())
        self.put_artifact(kind="results_jsonl", relative_path=path.name,
                          sha256_digest=atomic_io.file_sha256(path), schema_version=1)
