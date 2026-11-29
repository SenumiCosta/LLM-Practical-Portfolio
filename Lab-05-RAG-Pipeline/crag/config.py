import os
from dotenv import load_dotenv

load_dotenv()

# Paths
DATA_DIR = os.getenv("DATA_DIR", "data")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_crag")
COLLECTION = "university_docs"
RESULTS_DIR = "results"

# Models (Ollama)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")
# Judge used only in evaluation; a bigger model (e.g. llama3.1:8b) gives fairer grading
JUDGE_MODEL = os.getenv("JUDGE_MODEL", LLM_MODEL)

# Chunking / retrieval (same for baseline and corrective -> fair comparison)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4

# Corrective RAG settings
MAX_RETRIES = 2            # extra retrieval rounds after the first one
K_STEP = 2                 # k grows by this much on each retry
RELEVANT_THRESHOLD = 0.6   # chunk score >= this is kept as evidence
CORRECT_THRESHOLD = 0.7    # best chunk >= this -> retrieval is CORRECT
INCORRECT_THRESHOLD = 0.3  # best chunk < this -> retrieval is INCORRECT
MIN_RELEVANT_CHUNKS = 1
MAX_CONTEXT_CHUNKS = 6
VERIFY_THRESHOLD = 0.7     # share of supported sentences below this -> answer is unsupported
LEXICAL_SUPPORT_THRESHOLD = 0.8  # sentence whose word pairs are >= 80% in the evidence skips the LLM check

ABSTAIN_MESSAGE = (
    "I could not find enough evidence in the provided documents to answer this question."
)