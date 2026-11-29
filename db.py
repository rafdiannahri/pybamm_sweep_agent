import sqlite3, json, hashlib
from datetime import datetime
from pathlib import Path
import pybamm
from sim import RunSpec, PARAMETER_SET, SIM_VERSION

DB_PATH = Path(__file__).parent/"runs.db"

def init_db(path=DB_PATH):
    with sqlite3.connect(path) as conn:
        conn.execute("""
                    CREATE TABLE IF NOT EXISTS runs (
                        run_hash        TEXT PRIMARY KEY,
                        model           TEXT,
                        parameter_set   TEXT,
                        sim_version     INTEGER,
                        c_rate          REAL,
                        ambient_temp_C  REAL,
                        capacity_Ah     REAL,
                        end_voltage_V   REAL,
                        solve_time_s    REAL,
                        status          TEXT,
                        error_msg       TEXT,
                        pybamm_version  TEXT,
                        created_at      TEXT
                    )
                """)
        columns = [row[1] for row in conn.execute("PRAGMA table_info(runs)")]
        if "sim_version" not in columns:
            conn.execute("ALTER TABLE runs ADD COLUMN sim_version INTEGER")
def make_hash(spec: RunSpec) -> str:
    key = {
        **spec.model_dump(),
        "parameter_set": PARAMETER_SET,
        "sim_version": SIM_VERSION,
        "pybamm_version": pybamm.__version__,
    }
    raw = json.dumps(key, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()

def get_run(run_hash: str, path=DB_PATH) -> dict | None:
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM runs WHERE run_hash = ?",
                           (run_hash,)).fetchone()
    return dict(row) if row else None

def insert_run(spec: RunSpec, result: dict, path=DB_PATH):
    row = {
        "run_hash": make_hash(spec),
        "model": spec.model,
        "parameter_set": PARAMETER_SET,
        "sim_version": SIM_VERSION,
        "c_rate": spec.c_rate,
        "ambient_temp_C": spec.ambient_temp_C,
        "capacity_Ah": result["capacity_Ah"],
        "end_voltage_V": result["end_voltage_V"],
        "solve_time_s": result["solve_time_s"],
        "status": result["status"],
        "error_msg": result["error_msg"],
        "pybamm_version": pybamm.__version__,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    cols = ", ".join(row.keys())
    placeholders = ", ".join(f":{k}" for k in row.keys())
    with sqlite3.connect(path) as conn:
        conn.execute(f"INSERT OR REPLACE INTO runs ({cols}) VALUES ({placeholders})", row)