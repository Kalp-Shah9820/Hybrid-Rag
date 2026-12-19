# Hybrid-Rag restoration and retirement guide

Updated 19 December 2026 • Windows 11 PowerShell • Supersedes the 18 December guide

**CONDITIONALLY SAFE TO DELETE.** Replace the external guide and complete section 23 first. GitHub and public artifacts cover the inspected application data. No old API key, database dump, image export, environment archive or model cache backup is required for functional recovery.

## 1. Project overview

Hybrid-Rag implements RAG Stock Market Intelligence. It indexes financial news, retrieves relevant passages and asks Gemini for cited answers. The tested recovery target is the corpus and application functionality. Old database UUIDs, timestamps and exact approximate-search ordering are outside this target.

## 2. Architecture and technology stack

Streamlit calls FastAPI/Uvicorn. LangGraph coordinates query understanding, guardrails, hybrid search, reranking and generation. PostgreSQL stores text, JSONB metadata, 384-dimensional normalized embeddings, GIN full-text search and HNSW cosine search. Python handles ingestion and evaluation. No separate frontend build, GPU, worker, scheduler, broker or other database required. Chroma is a legacy import path.

## 3. GitHub repository information

https://github.com/Kalp-Shah9820/Hybrid-Rag.git • main tracks origin/main. Recovery commit **73338d315f9c9581635a0e86a6c74b2193f1c1b7**. Keep access to the repository. This document is external to the commit.

## 4. GitHub completeness audit

Local HEAD, live main and independent shallow clone matched. Clean before regenerating this guide. The commit includes all 11 former changes, including metrics, API, UI, Docker configuration, instructions and .env.example. The clone contained 35 tracked files. No submodules or LFS dependencies were identified. No separate source archive needed. The newly written guide will appear as untracked.

## 5. Software prerequisites

Use 64-bit Python 3.12 (tested 3.12.6), Git, Docker Desktop with Linux containers and WSL2. Enable virtualization. This guide uses the existing Compose DB and Windows Python apps. The optional app Dockerfile instead uses Python 3.11 slim. Install missing prerequisites, reboot after WSL setup if prompted, launch Docker Desktop and reopen PowerShell.

~~~powershell
wsl --install --no-distribution
winget install -e --id Git.Git
winget install -e --id Python.Python.3.12
winget install -e --id Docker.DockerDesktop
~~~

## 6. Required environment variables

After cloning in section 9, copy .env.example once. Keep the tracked template unchanged. Create a new Gemini key in Google AI Studio at https://aistudio.google.com/apikey using your own account and verify quota and billing before use. Replace the placeholder in GEMINI_API_KEY privately. Leave GOOGLE_API_KEY blank unless using it as the fallback. No need to recover the previous key. Never commit .env or build it into an image. Retire obsolete keys through their providers if no other app uses them.

| Variable | Fresh Windows host value or purpose |
|---|---|
| DATABASE_HOST | localhost |
| DATABASE_PORT | 5433, overriding the template's 5432 |
| DATABASE_NAME | rag_news |
| DATABASE_USER | postgres |
| DATABASE_PASSWORD | Generate a fresh random 32+ character alphanumeric password before initial DB creation |
| DATABASE_SSLMODE | prefer for local use |
| API_BASE_URL | http://localhost:8001, also set explicitly in UI shell |
| HF_TOKEN | Leave empty for these public artifacts |
| OPENAI_API_KEY | Optional provider for some evaluation paths |

Check shell overrides if configuration differs. Compose reads DATABASE_NAME, DATABASE_USER and DATABASE_PASSWORD to initialize POSTGRES_DB, POSTGRES_USER and POSTGRES_PASSWORD on empty storage only.

## 7. External service dependencies

GitHub, PyPI, Docker registry and Hugging Face supply code, packages, image and data. Google Gemini handles generation. Configured model names are gemini-2.5-flash, gemini-2.5-flash-lite and gemini-2.0-flash. Confirm availability with your new account before use. No provider call was made during verification. Generation and evaluation may incur charges or send data externally.

## 8. Data and model backup inventory

| Component | Recovery location and method | Verification | Retirement |
|---|---|---|---|
| Source, SQL, configuration and template | GitHub clone | SHA matched | After final Git check |
| Old .env | Create new values | Owner accepts replacement | No backup |
| rag_system_new_pgdata | Rebuild from XA7 | Full content comparison | After final checks |
| Models and dataset | Public revisions in section 12 | Metadata and SHA-256 matched | Leave shared caches alone |
| venv and bytecode | Reinstall packages | Existing environment passes pip check | Disposable |
| data, evaluation, uploads, custom weights | data empty, none identified | Local inspection | Review any new files |
| Guide | Owner's external archive | Updated copy pending | Preserve |
| Docker image | Registry digest | Manifest resolved | Only when unused |

No unique application records found. The stopped original was mounted read-only. PostgreSQL ran on an isolated RAM copy. Cluster inspection found PostgreSQL 15.4 with vector 0.5.1, one non-system role, standard databases and rag_news. The latter had one application table and four indexes. No additional application relations, large objects or custom non-extension functions found in inspected databases. There were 5,385 rows with vectors and 5,089 distinct doc_id values. All 5,385 tuples of doc_id, title, content, chunk_index and metadata matched regeneration including duplicate counts. Maximum absolute difference over regenerated vectors was about 1.02e-7. UUIDs, creation/update times, old credentials and physical index layout change on rebuild. Keep the volume if another system depends on old row IDs or exact historical state. No such dependency was found in the project.

## 9. Complete fresh installation guide

In a new PowerShell session use an empty destination. Complete section 6 when the editor opens. Stop on failed commands.

~~~powershell
Set-Location $HOME
if (Test-Path Hybrid-Rag) { throw 'Choose an empty workspace' }
git clone --branch main https://github.com/Kalp-Shah9820/Hybrid-Rag.git Hybrid-Rag
if ($LASTEXITCODE) { throw 'Clone failed' }
Set-Location Hybrid-Rag
git switch --detach 73338d315f9c9581635a0e86a6c74b2193f1c1b7
if ((git rev-parse HEAD) -ne '73338d315f9c9581635a0e86a6c74b2193f1c1b7') { throw 'Unexpected revision' }
Copy-Item .env.example .env
notepad.exe .env
py -3.12 -m venv .venv
$p='.\.venv\Scripts\python.exe'
& $p -m pip install --upgrade pip
~~~

These direct constraints reflect installed versions, not a fully resolved lock. Use them in a new Windows environment. Torch and other packages are large. The audit reused installed packages. Only run these downloads when ready.

~~~powershell
@'
langchain==1.2.14
langchain-community==0.4.1
langchain-openai==1.1.12
langchain-huggingface==1.2.1
langchain-text-splitters==1.1.1
langgraph==1.1.4
openai==2.30.0
google-genai==1.70.0
sentence-transformers==5.3.0
torch==2.11.0
transformers==5.4.0
huggingface-hub==1.8.0
psycopg2-binary==2.9.11
pgvector==0.4.2
chromadb==1.5.5
sqlalchemy==2.0.48
asyncpg==0.31.0
pandas==3.0.2
datasets==4.8.4
tiktoken==0.12.0
fastapi==0.135.3
uvicorn==0.42.0
streamlit==1.56.0
cohere==5.21.1
langchain-cohere==0.5.0
pydantic==2.12.5
pydantic-settings==2.13.1
python-dotenv==1.2.2
pyyaml==6.0.3
ragas==0.4.3
rich==14.3.3
loguru==0.7.3
httpx==0.28.1
'@ | Set-Content -Encoding ascii .venv\constraints.txt
& $p -m pip install -r requirements.txt langchain-text-splitters pytest -c .venv\constraints.txt
if ($LASTEXITCODE) { throw 'Dependency resolution failed' }
& $p -m pip check
~~~

## 10. Docker restoration guide

Use a fresh machine with free port 5433 and no existing rag_postgres or hybridrestore_pgdata. The original used project rag_system_new. A separate project name avoids volume reuse. Restrict DB access to the local host through the firewall. Original Compose publishes on all interfaces.

~~~powershell
docker version
docker compose version
docker compose -p hybridrestore config -q
docker ps -a --filter name=rag_postgres
docker volume ls --filter name=hybridrestore_pgdata
$img='ankane/pgvector@sha256:956744bd14e9cbdf639c61c2a2a7c7c2c48a9c8cdd42f7de4ac034f4e96b90f8'
docker pull $img
if ($LASTEXITCODE) { throw 'Image unavailable' }
docker tag $img ankane/pgvector:latest
docker compose -p hybridrestore up -d --pull never postgres
docker compose -p hybridrestore ps
docker logs --tail 30 rag_postgres
docker exec rag_postgres pg_isready -U postgres -d rag_news
~~~

Wait for accepting connections. Compose creates hybridrestore_default and hybridrestore_pgdata mounted at /var/lib/postgresql/data, port 5433 to 5432. No health checks defined. The original image is old. Keep it isolated for reproduction.

For optional full Docker execution, first implement the approved fixes in section 22 on a future checkout. Avoid building the current unrestricted context. Both services build from the root using Dockerfile with build-essential and libpq-dev, bind ./data to /app/data and use .env. API uses postgres:5432. UI uses http://api:8001. Service order is postgres, api, ui with unless-stopped restarts. Once ingestion has finished and the fixes are applied, use these instead of host app processes:

~~~powershell
docker pull python:3.11-slim
docker compose -p hybridrestore build --pull --no-cache api ui
docker compose -p hybridrestore up -d --no-deps api
docker compose -p hybridrestore logs --tail 50 api
Invoke-RestMethod http://localhost:8001/health
docker compose -p hybridrestore up -d --no-deps ui
~~~

## 11. Database restoration guide

Use the empty database created in section 10. No dump restoration or manual migrations needed. Ingestion renders sql/postgres_pgvector_schema.sql, enables vector, creates the table, GIN and document indexes, inserts chunks and builds HNSW. Raw SQL contains substitution tokens. Any nonempty table makes ingestion skip, even after a partial import. Investigate unexpected counts before proceeding. The README's scripts.migrate_chroma_to_postgres module is absent. No legacy data was present.

## 12. Model and dataset restoration

The stock command is **python -m scripts.ingest**. It follows upstream defaults. For a repeatable rebuild use the following pinned alternative instead. It runs the same ingestion code with a fixed train file and model paths in memory. No repository modifications needed. Reuse the same PowerShell session for the API.

| Artifact | Exact repository | Revision used |
|---|---|---|
| Embedding | sentence-transformers/all-MiniLM-L6-v2 | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | c5ee24cb16019beea0893ab7796b1df96625c6b8 |
| XA7 train | XA7/News-dataset-for-Stock-Market-news-classification | 9c7bb8c636470d4bb35b6d79d9ca71f68dda7c73 |

The reranker alias resolves to cross-encoder/ms-marco-MiniLM-L6-v2. Its live main was 233902d25c440f23af6f7d6e94d2946bac0bee0a. Use the tested older revision above. No need for the other cached embedding revision or test split. Download about 182 MB of weights plus tokenizer files and training data on first use.

~~~powershell
$p='.\.venv\Scripts\python.exe'
$pins=@'
from huggingface_hub import snapshot_download, hf_hub_download
from hashlib import sha256
from pathlib import Path
from src.config import settings
def checked(path, expected):
    if sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise RuntimeError('Artifact checksum mismatch')
patterns=['*.json','*.txt','model.safetensors','1_Pooling/*']
emb=snapshot_download('sentence-transformers/all-MiniLM-L6-v2',revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41',allow_patterns=patterns)
rank=snapshot_download('cross-encoder/ms-marco-MiniLM-L-6-v2',revision='c5ee24cb16019beea0893ab7796b1df96625c6b8',allow_patterns=patterns)
train=hf_hub_download('XA7/News-dataset-for-Stock-Market-news-classification','train_data.parquet',repo_type='dataset',revision='9c7bb8c636470d4bb35b6d79d9ca71f68dda7c73')
checked(Path(emb)/'model.safetensors','53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db')
checked(Path(rank)/'model.safetensors','821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae')
checked(train,'06c43aef4ea631d283e0512e372e7da229ebb52a17ae2af8849eaeb8262e8ead')
settings.embedding.model_name=emb
settings.reranker.model_name=rank
'@
$ingest=@'
import pyarrow.parquet as pq
import src.ingestion as pipeline
pipeline.load_xa7_dataset=lambda: pq.read_table(train).to_pylist()
pipeline.run_ingestion()
'@
($pins + [Environment]::NewLine + $ingest) | & $p -
if ($LASTEXITCODE) { throw 'Check ingestion logs' }
docker exec rag_postgres psql -U postgres -d rag_news -c 'SELECT count(*),count(embedding),count(DISTINCT doc_id) FROM document_chunks' -c '\di'
~~~

Expect 5,383 training records, 5,385 chunks, 5,385 vectors, 5,089 distinct document IDs and four indexes. The splitter uses 300 characters with overlap 50. No checkpoint training or manual vector export required.

## 13. Application execution commands

For pinned model paths, reuse $pins from section 12 each time you open a fresh API shell. Startup normally validates Gemini. Run with a new key and provider authorization. For a local DB-only smoke test insert settings.generator.validate_model_on_startup=False in the Python block before uvicorn.run and avoid /ask.

~~~powershell
$serve=@'
import uvicorn
uvicorn.run('api.main:app',host='127.0.0.1',port=8001)
'@
($pins + [Environment]::NewLine + $serve) | & .\.venv\Scripts\python.exe -
~~~

The ordinary unpinned equivalent is **.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8001**. In another terminal:

~~~powershell
Set-Location "$HOME\Hybrid-Rag"
$env:API_BASE_URL='http://localhost:8001'
.\.venv\Scripts\python.exe -m streamlit run ui/app.py --server.address 127.0.0.1 --server.port 8501
~~~

## 14. Testing and verification

From a third shell at the clone root:

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q tests
Invoke-RestMethod http://localhost:8001/health
Invoke-RestMethod http://localhost:8001/stats
(Invoke-WebRequest -UseBasicParsing http://localhost:8501/_stcore/health).Content
~~~

Expect status ok, db_connected true, total_chunks 5385 and UI ok. Two fixture failures are known at the pinned commit. Only with authorized provider access and acceptable cost:

~~~powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8001/ask -ContentType application/json -Body '{"query":"What earnings news is available for Apple?"}'
~~~

Check actual answer, evidence and is_grounded. An error can be returned with HTTP 200. Optional provider-dependent modules are src.list_models, src.evaluation and scripts.measure_metrics. Preserve any future data/eval_results.json and data/metrics_report.json if valuable.

## 15. Expected application URLs and ports

Streamlit http://localhost:8501 • FastAPI http://localhost:8001/docs • GET /health and /stats • POST /ask • PostgreSQL localhost:5433. Inside Compose use postgres:5432 and api:8001.

## 16. Troubleshooting

- Use explicit ports. Plain Uvicorn defaults to 8000. Check collisions with Get-NetTCPConnection -State Listen. Never stop unrelated applications.
- Startup catches exceptions and may skip database initialization if Gemini validation fails. Check DB connectivity and counts separately.
- For DB login failure, check original initialization credentials and host port. Never reset an existing volume to resolve a connection error.
- If pinned artifact verification fails, check upstream availability and network settings. Clear HF_HUB_OFFLINE in a fresh online shell if needed. Do not silently switch embedding models.
- Compose's obsolete version warning is nonfatal. Build errors may reflect dependency drift. Use Windows host apps first.

## 17. Safe shutdown and restart

Use Ctrl+C in each application terminal. For the restored database only:

~~~powershell
docker compose -p hybridrestore stop postgres
docker compose -p hybridrestore start postgres
docker exec rag_postgres pg_isready -U postgres -d rag_news
~~~

Repeat section 13 after readiness. For optional container apps use docker compose -p hybridrestore stop ui api before DB shutdown and docker compose -p hybridrestore start api ui after DB readiness.

## 18. Project-specific Docker cleanup commands

**Future retirement only.** Run section 23 first. The original Compose label referenced the parent checkout path. Confirm the same cluster is no longer needed by any other checkout. The three IDs below are the two exited audit helpers and original stopped rag_postgres. No project API or UI containers or images were present. Do not touch Structural_RAG, native PostgreSQL, shared caches or anonymous volumes.

~~~powershell
docker ps -a --filter volume=rag_system_new_pgdata
docker ps -a --filter network=rag_system_new_default
docker ps -a --filter ancestor=ankane/pgvector:latest
docker volume inspect rag_system_new_pgdata
docker network inspect rag_system_new_default
docker inspect --format '{{.Id}} {{.Name}} {{.State.Status}} {{json .Mounts}}' 26b753a4f5cc 5cb84457b751 843712a9442b
~~~

Expect only rag_postgres on the project network, rag_postgres and hybrid-audit-73338d3 referencing the volume, and those two plus hybrid-rebuild-73338d3 using the image. Stop if anything changed. The following permanently removes the specified resources. No force options.

~~~powershell
docker rm 26b753a4f5cc 5cb84457b751 843712a9442b
if ($LASTEXITCODE) { throw 'Review container ownership and state' }
docker network rm rag_system_new_default
docker volume rm rag_system_new_pgdata
if ($LASTEXITCODE) { throw 'Review volume usage' }
# Only if the tag still points to the audited digest and no other project needs it
if ((docker image inspect ankane/pgvector:latest --format '{{.Id}}') -eq 'sha256:956744bd14e9cbdf639c61c2a2a7c7c2c48a9c8cdd42f7de4ac034f4e96b90f8') {
  docker image rm ankane/pgvector:latest
}
~~~

## 19. Local files safe to delete

After section 23, target only the inner checkout. The following commands are for the original computer. Run them separately from the Docker steps. Review the preview and all ignored files. Do not proceed if links or new work appear.

~~~powershell
$root='C:\Users\Kalp Shah\Desktop\RAG_System_new\RAG_System_new'
Set-Location $HOME
if ((Resolve-Path -LiteralPath $root -ErrorAction Stop).Path -ne $root) { throw 'Path mismatch' }
if ((Get-Item -LiteralPath $root -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Linked root' }
if (Get-ChildItem -LiteralPath $root -Force -Recurse -Attributes ReparsePoint -ErrorAction Stop) { throw 'Review links' }
if ((git -C $root rev-parse HEAD) -ne '73338d315f9c9581635a0e86a6c74b2193f1c1b7') { throw 'Revision changed' }
$changes=git -C $root status --porcelain -uall
if ($LASTEXITCODE -or ($changes | Where-Object { $_ -ne '?? Hybrid-Rag_RESTORE.md' })) { throw 'Review new work' }
git -C $root status --ignored --short
Remove-Item -LiteralPath $root -Recurse -Force -WhatIf
~~~

Only after reviewing the preview and confirming the external guide hash, in that same PowerShell session:

~~~powershell
Remove-Item -LiteralPath 'C:\Users\Kalp Shah\Desktop\RAG_System_new\RAG_System_new' -Recurse -Force -Confirm
~~~

The checkout is approximately 1.53 GB decimal, mostly venv, with no multiply linked regular files identified in the earlier measurement. The image has 627.5 MB unique layers and the volume 106.5 MB. Combined theoretical recovery about 2.26 GB from current usage. Relative to before both audits, about 2.16 GB net if retaining the two temporary audit directories (103.37 MB together). Docker Desktop can retain allocated virtual disk space. Do not count shared HF caches. No backup duplication required.

## 20. Files and data that must be preserved

Replace the previous external guide with this version. Compare both hashes before retirement. The external location requires owner input.

~~~powershell
$external=Read-Host 'Full external path to updated Hybrid-Rag_RESTORE.md'
$inside='C:\Users\Kalp Shah\Desktop\RAG_System_new\RAG_System_new\Hybrid-Rag_RESTORE.md'
if ((Get-FileHash -LiteralPath $inside -ErrorAction Stop).Hash -ne (Get-FileHash -LiteralPath $external -ErrorAction Stop).Hash) { throw 'Guide mismatch' }
~~~

Confirm the external file is independent and outside the deletion tree. Keep GitHub access and any new user-created work. No private .env copy needed for this recovery target.

## 21. Restoration verification results

- Executed a live ref comparison, fresh clone, Compose syntax check with env resolution skipped, existing pip check, Docker registry manifest lookup and public revision metadata checks. Local SHA-256 matched both weight files and train_data.parquet. Pinned offline loading and parquet chunk count passed.
- Ran the cloned ingestion pipeline against a separate empty RAM-backed PostgreSQL instance using the existing image, installed packages and offline HF cache. All 5,385 rows inserted and HNSW built. FastAPI TestClient with Gemini startup validation disabled returned HTTP 200 for /health, /stats and /docs, db_connected true and total_chunks 5385. Apple earnings produced five retrieved and five reranked results. Both models logged unexpected position_ids buffers but inference succeeded.
- Streamlit AppTest with simulated HTTP reads showed zero exceptions. Unchanged pytest suite passed one and failed two. Supplying entities=[] in memory let all three test functions pass. No edits applied.
- No clean dependency installation, full image pull or build, fresh weight download, combined pinned online procedure, live browser-to-API session or Gemini answer tested. No operation on Structural_RAG. Both newly created helpers exited successfully and remain present. The original container remained stopped. No files or Docker resources removed.

## 22. Outstanding blockers and proposed changes

These are proposals only. Obtain approval before editing, committing or pushing.

| File | Proposed change |
|---|---|
| docker-compose.yml | Replace 8001:8000 with 127.0.0.1:8001:8001. Keep Dockerfile on 8001 and UI on http://api:8001. Bind DB and UI to loopback for local use. Add pg_isready health check and wait for DB readiness. |
| tests/test_retriever.py | Add entities=[] to QueryBundle constructors at lines 34 and 86. Retain required production field. |
| .dockerignore | Create an allowlist as below before building. |
| requirements.txt and test dependencies | Declare langchain-text-splitters directly and pytest separately. Generate and validate separate transitive locks for Windows Python 3.12 and Linux Python 3.11, including CPU Torch. Pin the image digest and HF revisions. |
| README.md | Use DB 5433 on host, 5432 within Compose, explicit Uvicorn 8001 and section 13 UI command. Remove missing migration command. Document .env overrides, pinned ingestion, metrics and known test failures. |

Proposed .dockerignore:

~~~text
**
!Dockerfile
!requirements.txt
!api/
!api/*.py
!src/
!src/*.py
!scripts/
!scripts/*.py
!ui/
!ui/*.py
!config/
!config/settings.yaml
!sql/
!sql/postgres_pgvector_schema.sql
~~~

## 23. Final archival checklist

- [ ] Replace the old external guide, verify its hash and confirm it opens independently.
- [ ] Recheck git ls-remote origin refs/heads/main against section 3 and inspect git status including ignored data. Expect only the guide as new work.
- [ ] Confirm that regenerated UUIDs and timestamps are acceptable, no new DB writes occurred and no other checkout needs the original volume or image.
- [ ] Accept the untested clean install and Gemini path or complete those checks before retiring the machine. No additional database or model backup needed for the verified corpus.
- [ ] Only after these checks, use sections 18 and 19 if retiring the original installation.

## 24. Final deletion readiness verdict

**CONDITIONALLY SAFE TO DELETE.** The committed code and indexed news corpus were recovered. The updated external guide and final ownership checks are pending. Complete clean-machine and provider verification remains outstanding. Keep the current installation until the applicable checks above are complete.
