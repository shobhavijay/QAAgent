"""
Central configuration — all values overridable via environment variables or CLI flags.
CLI flags (passed via main.py) take highest priority, then env vars, then defaults.
"""
import os
from pathlib import Path

# ── Package root (qaagent/ directory) ─────────────────────────────────
BASE_DIR = Path(__file__).parent

# ── Vectorstore — bundled inside the package ───────────────────────────
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

# ── Data directories — user-supplied documents (outside the package) ──
# Override with QAAGENT_DATA_DIR env var to point at your document folder.
DATA_DIR        = Path(os.getenv("QAAGENT_DATA_DIR", Path.cwd() / "data"))
PAPERS_DIR      = DATA_DIR / "papers"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"

# ── Memory (conversation checkpoints) — written to CWD/memory/ ────────
MEMORY_DIR = Path(os.getenv("QAAGENT_MEMORY_DIR", Path.cwd() / "memory"))

# ── Embedding model (local Ollama) ────────────────────────────────────
EMBED_MODEL     = os.getenv("EMBED_MODEL",     "nomic-embed-text")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ── Synthesis model (via Ollama) ──────────────────────────────────────
LLM_MODEL = os.getenv("LLM_MODEL", "mistral:7b-instruct-q4_K_M")

# ── Retrieval ─────────────────────────────────────────────────────────
TOP_K               = int(os.getenv("TOP_K",         "10"))
CHUNK_SIZE          = int(os.getenv("CHUNK_SIZE",    "1200"))
CHUNK_OVERLAP       = int(os.getenv("CHUNK_OVERLAP", "150"))
CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
COLLECTION_NAME     = os.getenv("COLLECTION_NAME",     "qa_knowledge_base")

# ── Reasoner thresholds (overridable via CLI flags) ───────────────────
SUFFICIENCY_THRESHOLD = float(os.getenv("SUFFICIENCY_THRESHOLD", "0.65"))
MIN_COVERAGE          = float(os.getenv("MIN_COVERAGE",           "0.40"))
HUMAN_THRESHOLD       = float(os.getenv("HUMAN_THRESHOLD",        "0.40"))
MAX_HOPS              = int(os.getenv("MAX_HOPS", "1"))

# ── Derived threshold ─────────────────────────────────────────────────
HARD_FLOOR_FRACTION = 0.50   # 50% of HUMAN_THRESHOLD
