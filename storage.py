"""Small persistent application state; analytics remain immutable artifacts."""
import json
import os
from config import ROOT, CACHE

def connection():
    import psycopg
    return psycopg.connect(os.environ['DATABASE_URL'], connect_timeout=10)

def initialize():
    if os.getenv('DATABASE_URL'):
        with connection() as conn:
            conn.execute('CREATE TABLE IF NOT EXISTS fraudlens_state (key text PRIMARY KEY, value jsonb NOT NULL, updated_at timestamptz NOT NULL DEFAULT now())')

def read(key, default):
    if os.getenv('DATABASE_URL'):
        with connection() as conn:
            row = conn.execute('SELECT value FROM fraudlens_state WHERE key=%s', (key,)).fetchone()
        return row[0] if row else default
    path = ROOT/'settings.local.json' if key=='powerbi' else CACHE/'reviews.json'
    return json.loads(path.read_text()) if path.exists() else default

def write(key, value):
    if os.getenv('DATABASE_URL'):
        from psycopg.types.json import Jsonb
        with connection() as conn:
            conn.execute('INSERT INTO fraudlens_state(key,value) VALUES (%s,%s) ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=now()', (key,Jsonb(value)))
    else:
        path = ROOT/'settings.local.json' if key=='powerbi' else CACHE/'reviews.json'
        path.write_text(json.dumps(value,indent=2))
