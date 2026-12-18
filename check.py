"""End-to-end check with the real models (and Groq, if a key is set)."""
import os, tempfile, tomllib
from pathlib import Path
from rag.store import KnowledgeBase
from rag.llm import answer, REFUSAL

secrets = Path(".streamlit/secrets.toml")
if secrets.exists():
    os.environ.setdefault("GROQ_API_KEY", tomllib.loads(secrets.read_text()).get("GROQ_API_KEY", ""))

def report(name, ok):
    print("PASS" if ok else "FAIL", name)

folder = tempfile.mkdtemp()
kb = KnowledgeBase(folder)
for path in Path("data/documents").iterdir():
    kb.add(path.name, path.read_bytes())
report("index 12 documents", len(kb.files()) == 12)
report("index survives reload", len(KnowledgeBase(folder).chunks) == len(kb.chunks))
q = "Which embedding model is selected?"
chunks, _ = kb.search(q)
report("retrieves architecture document", any(c["filename"].startswith("PROJ-002") for c in chunks))
if os.getenv("GROQ_API_KEY"):
    report("grounded answer", "all-MiniLM-L6-v2" in answer(q, chunks).replace("\u2011", "-"))
    q = "What is Alex's blood group?"
    report("refuses unknown question", REFUSAL[:-1] in answer(q, kb.search(q)[0]))
else:
    print("SKIP answer tests: no GROQ_API_KEY")
