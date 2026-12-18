# Personal Knowledge Management Assistant

## Quick start
Windows: double-click `run_windows.bat`. Mac/Linux: `bash run.sh`.
Then click **Load sample documents**. `python check.py` tests the real system.

## Manual run
1. Python 3.12: `python -m venv .venv`, activate it, `pip install -r requirements.txt`
2. Get a key at console.groq.com; copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`
3. `streamlit run app.py` (first run downloads the two models)
4. `python evaluate.py`

## Deploy (Streamlit Community Cloud)
Push to GitHub, create an app at share.streamlit.io with `app.py`, choose Python 3.12, paste the secrets.
Frontend and Python backend run in that one process; the LLM runs on Groq.

## Declarations
| Item | Detail |
|---|---|
| Dataset | P20 Personal Knowledge Base v1 (synthetic) |
| Embeddings | all-MiniLM-L6-v2, Apache-2.0 |
| Reranker | ms-marco-MiniLM-L-6-v2, Apache-2.0 |
| LLM | openai/gpt-oss-20b (Apache-2.0) via Groq API; check current free limits |
| Hosting | CPU only; Streamlit Community Cloud |

## Flow
upload -> extract -> chunk -> embed -> save | question -> dense + BM25 -> RRF -> rerank -> top-k -> LLM -> answer + citations

## Limitations
- No OCR; DOCX tables are skipped.
- One shared library: not multi-user (the password only restricts access).
- Community Cloud disk is temporary, so uploads can vanish on restart. Persistence works locally.
- The similarity threshold is not tuned. Citations do not guarantee correctness.

## Viva practice (do these without AI help)
| Task | Where |
|---|---|
| Change the prompt | `SYSTEM` in rag/llm.py |
| Change chunk size / overlap (re-index after) | `chunk()` in rag/ingest.py |
| Change top-k or threshold defaults | sliders in app.py |
| Add input validation (e.g. question too short) | app.py, after `question =` |
| Add a file type such as .md | `extract()` and the uploader list |

Likely questions: Why chunk with overlap? Why normalise embeddings? Bi-encoder vs cross-encoder?
Why fuse ranks instead of scores? What happens if nothing relevant is found?
