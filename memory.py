import os
import glob
import sqlite3


class ShardedMemory:
    """
    50.000 kayıt dolunca yeni bir SQLite dosyasına (shard) geçen bellek.
    Dosya adları: memory_0000.db, memory_0001.db, ...
    """

    def __init__(self, db_dir, max_per_db=50_000):
        self.db_dir = db_dir
        self.max_per_db = max_per_db
        os.makedirs(db_dir, exist_ok=True)

        self.db_index = self._find_active_index()
        self.conn = self._connect(self.db_index)
        self._init_schema(self.conn)
        self.count = self._count(self.conn)

    # ---------- altyapı ----------
    def _db_path(self, idx):
        return os.path.join(self.db_dir, f"memory_{idx:04d}.db")

    def _connect(self, idx):
        return sqlite3.connect(self._db_path(idx))

    def _init_schema(self, conn):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                input  TEXT UNIQUE NOT NULL,
                output TEXT NOT NULL,
                source TEXT DEFAULT 'user',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()

    def _count(self, conn):
        return conn.execute("SELECT COUNT(*) FROM memory").fetchone()[0]

    def _find_active_index(self):
        files = sorted(glob.glob(os.path.join(self.db_dir, "memory_*.db")))
        if not files:
            return 0
        last = files[-1]
        idx = int(os.path.basename(last).split("_")[1].split(".")[0])
        c = sqlite3.connect(last)
        cnt = c.execute("SELECT COUNT(*) FROM memory").fetchone()[0]
        c.close()
        return idx + 1 if cnt >= self.max_per_db else idx

    def _rotate(self):
        """Mevcut shard doldu, yenisine geç."""
        self.conn.close()
        self.db_index += 1
        self.conn = self._connect(self.db_index)
        self._init_schema(self.conn)
        self.count = 0
        print(f"[bellek] yeni veritabanı açıldı -> {self._db_path(self.db_index)}")

    # ---------- public API ----------
    def get(self, text):
        """Tam eşleşme (tüm shard'larda arar)."""
        for path in sorted(glob.glob(os.path.join(self.db_dir, "memory_*.db"))):
            c = sqlite3.connect(path)
            row = c.execute(
                "SELECT output FROM memory WHERE input = ?", (text,)
            ).fetchone()
            c.close()
            if row:
                return row[0]
        return None

    def put(self, text, output, source="user"):
        """Kaydı ekler; shard doluysa yenisine geçer."""
        if self.count >= self.max_per_db:
            self._rotate()
        existing = self.conn.execute(
            "SELECT id FROM memory WHERE input = ?", (text,)
        ).fetchone()
        if existing:
            self.conn.execute(
                "UPDATE memory SET output = ?, source = ? WHERE input = ?",
                (output, source, text),
            )
        else:
            self.conn.execute(
                "INSERT INTO memory (input, output, source) VALUES (?, ?, ?)",
                (text, output, source),
            )
            self.count += 1
        self.conn.commit()

    def all_entries(self):
        """Tüm shard'lardaki (input, output) çiftlerini döndürür."""
        for path in sorted(glob.glob(os.path.join(self.db_dir, "memory_*.db"))):
            c = sqlite3.connect(path)
            try:
                for row in c.execute("SELECT input, output FROM memory"):
                    yield row
            finally:
                c.close()

    def total_count(self):
        total = 0
        for path in glob.glob(os.path.join(self.db_dir, "memory_*.db")):
            c = sqlite3.connect(path)
            total += c.execute("SELECT COUNT(*) FROM memory").fetchone()[0]
            c.close()
        return total

    def shard_count(self):
        return len(glob.glob(os.path.join(self.db_dir, "memory_*.db")))
