# sqlite caches for generations and scores so every stage can resume
import os
import sqlite3
from pathlib import Path

import numpy as np


class KVCache:
    """sqlite key-value cache so long runs can resume."""
    def __init__(self,path):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True); self._con=None; self._pid=None
        self.con.execute("CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value BLOB NOT NULL)")
        self.con.commit()

    @property
    def con(self):
        if self._con is None or self._pid!=os.getpid():
            self._con=sqlite3.connect(str(self.path),timeout=120); self._con.execute("PRAGMA journal_mode=DELETE")
            self._con.execute("PRAGMA synchronous=FULL"); self._pid=os.getpid()
        return self._con

    def get(self,key):
        """cached value or None."""
        row=self.con.execute("SELECT value FROM kv WHERE key=?",(key,)).fetchone()
        return None if row is None else row[0]

    def put_many(self,items):
        """stores many key-value pairs."""
        with self.con:
            self.con.executemany("INSERT OR REPLACE INTO kv (key, value) VALUES (?, ?)",items)

    def get_text(self,key):
        v=self.get(key); return None if v is None else v.decode("utf-8")

    def get_array(self,key):
        v=self.get(key); return None if v is None else np.frombuffer(v,dtype=np.float32).copy()
