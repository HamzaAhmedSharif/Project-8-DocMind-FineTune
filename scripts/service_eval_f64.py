"""F6.4 service-path evaluation: unchanged P7 service (p73 image) with the
generator swapped to local Ollama models through the reasoning_effort shim.

Adapted from Project 7's evaluation/run_service_eval.py (read-only wrt P7).
Runs the 16 PAPER16 questions (12 doc + 4 absent) through the full service
path (retrieval + reranker + evidence gate + generator) for two generators:
docmind-ft (the P8 fine-tune, q8_0) and llama3.2:3b (the raw base).
Exploratory run declared in F6; results go to
evaluation/results/service_path.json, raw answers to
reports/service-path-raw.json (local-only).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import psycopg

P8 = Path(__file__).resolve().parent.parent
P7 = Path(r"A:\HDD\Work\VS Code - Python\GitHub\Project-7-DocMind-Service")
sys.path.insert(0, str(P7))
sys.path.insert(0, str(P8))

from evaluation.questions import QUESTIONS  # noqa: E402

from evaluation import scoring  # noqa: E402

# P8's primary abstention rule, copied verbatim from docmind_ft.metrics
# (is_abstention_primary + vendored ABSTAIN_PATTERNS). Importing
# docmind_ft.metrics here would install P8's vendored docmind_service
# alias and shadow P7's real package.
_NO_EVIDENCE_ANSWER = "I could not find relevant information in the indexed documents."
_CITATION_MARKER = re.compile(r"\[c\d+\]", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
_ABSTAIN_PATTERNS = [
    r"(does\s*not|doesn't|did\s*not|didn't|do\s*not|don't)\s*(contain|mention|provide|include|report|specify|state|cover|discuss|address|give|have|say|offer|present)",
    r"\bnot\s*(mentioned|provided|reported|specified|stated|covered|discussed|addressed|included|found|available|present|given)\b",
    r"\bno\s*(information|mention|data|evidence|details|reference|record)\b",
    r"\b(cannot|can't|can\s*not|unable\s*to)\s*(find|answer|determine|locate|confirm)",
    r"\b(isn't|is\s*not|wasn't|was\s*not|aren't|are\s*not)\s*(mentioned|provided|reported|specified|stated|covered|discussed|included|available|present|given)",
    r"\b(not|n't)\s*(in|within)\s*the\s*(provided\s*|given\s*)?(context|document|paper|text|excerpt)",
]


def is_abstention_primary(output: str) -> bool:
    text = output.strip()
    if text == _NO_EVIDENCE_ANSWER:
        return True
    if _CITATION_MARKER.search(text):
        return False
    if len(text.split()) > 40:
        return False
    match = _SENTENCE_END.search(text)
    first_sentence = text[: match.end()] if match else text
    if len(first_sentence.split()) > 25:
        return False
    cleaned = re.sub(r"\s+", " ", first_sentence).strip()
    return any(re.search(p, cleaned, re.IGNORECASE) for p in _ABSTAIN_PATTERNS)


BASE = "http://127.0.0.1:8010"
CONTAINER = "docmind-eval"
ADMIN_DSN = "postgresql://postgres@127.0.0.1:5433/postgres"
EVAL_DSN_HOST = "postgresql://postgres@127.0.0.1:5433/docmind_eval"
EVAL_DSN_CONTAINER = "postgresql://postgres@host.docker.internal:5433/docmind_eval"
IMAGE = "docmind-service:p73"
PAPER_THRESHOLD = 0.35
SHIM_URL = "http://127.0.0.1:11435"
RUNS = {"FT": "docmind-ft", "BASE": "llama3.2:3b"}


def docker(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=300)


def http(method: str, path: str, body: bytes | None, headers: dict, timeout: float = 60.0):
    request = urllib.request.Request(BASE + path, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except Exception as exc:
        return 0, str(exc).encode()


def http_json(method: str, path: str, payload: dict | None, headers: dict, timeout: float = 60.0):
    body = json.dumps(payload).encode() if payload is not None else None
    merged = {"Content-Type": "application/json", **headers}
    status, raw = http(method, path, body, merged, timeout)
    try:
        return status, json.loads(raw.decode("utf-8", "replace"))
    except Exception:
        return status, {}


def multipart(filename: str, data: bytes):
    boundary = "----docmind" + uuid.uuid4().hex
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
    ).encode()
    return (
        head + data + f"\r\n--{boundary}--\r\n".encode(),
        f"multipart/form-data; boundary={boundary}",
    )


def shim_up() -> bool:
    # The shim implements only POST /v1/chat/completions; any HTTP response
    # (even 501 for GET) means it is listening. Connection errors mean down.
    try:
        req = urllib.request.Request(SHIM_URL + "/v1/models")
        with urllib.request.urlopen(req, timeout=5):
            return True
    except urllib.error.HTTPError:
        return True
    except Exception:
        return False


def ensure_shim() -> None:
    if shim_up():
        print("shim already up")
        return
    python = r"B:\Applications\MiniConda\envs\docmind-ft\python.exe"
    err_log = open(P8 / "reports" / "logs" / "shim.err.log", "ab")
    subprocess.Popen(
        [python, str(P8 / "scripts" / "openai_shim.py"), "--port", "11435"],
        stdout=subprocess.DEVNULL,
        stderr=err_log,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    for _ in range(20):
        time.sleep(1)
        if shim_up():
            print("shim started")
            return
    raise SystemExit("shim did not come up on 11435")


def probe_model(model: str) -> None:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with the word OK."}],
            "max_tokens": 5,
            "temperature": 0,
        }
    ).encode()
    req = urllib.request.Request(
        SHIM_URL + "/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer ollama-local"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        body = json.loads(response.read().decode())
    text = body["choices"][0]["message"]["content"]
    print(f"probe {model}: {text.strip()[:40]!r}")


def wait_readyz(timeout_s: float = 240.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        status, _ = http("GET", "/readyz", None, {}, timeout=10)
        if status == 200:
            return
        time.sleep(3)
    logs = docker("logs", "--tail", "40", CONTAINER)
    raise SystemExit(f"container never became ready:\n{logs.stdout}\n{logs.stderr}")


def start_container(model: str) -> None:
    assert "host.docker.internal" in EVAL_DSN_CONTAINER and "neon" not in EVAL_DSN_CONTAINER
    docker("rm", "-f", CONTAINER)
    args = [
        "run",
        "-d",
        "--name",
        CONTAINER,
        "-m",
        "512m",
        "--env-file",
        str(P7 / ".env"),
        "-e",
        f"DOCMIND_DATABASE_URL={EVAL_DSN_CONTAINER}",
        "-e",
        "DOCMIND_AUTO_MIGRATE=true",
        "-e",
        "DOCMIND_LLM_PROVIDER=hosted",
        "-e",
        "DOCMIND_LLM_BASE_URL=http://host.docker.internal:11435/v1",
        "-e",
        f"DOCMIND_LLM_MODEL={model}",
        "-e",
        "DOCMIND_LLM_API_KEY=ollama-local",
        "-e",
        "DOCMIND_CACHE_ENABLED=false",
        # Local provider is unmetered: lift the Groq free-tier pacing
        # (hosted_tpm 8000, max wait 20s) that 503s burst traffic.
        "-e",
        "DOCMIND_HOSTED_TPM=1000000",
        "-e",
        "DOCMIND_HOSTED_RPM=100000",
        "-e",
        "DOCMIND_LLM_MAX_WAIT_SECONDS=300",
        "-e",
        f"DOCMIND_EVIDENCE_MIN_SCORE={PAPER_THRESHOLD}",
        "-e",
        "DOCMIND_REQUIRE_CITATION=true",
        "-p",
        "8010:8000",
        IMAGE,
    ]
    result = docker(*args)
    if result.returncode != 0:
        raise SystemExit(f"docker run failed: {result.stderr}")
    wait_readyz()


def fresh_database() -> None:
    docker("rm", "-f", CONTAINER)
    with psycopg.connect(ADMIN_DSN, autocommit=True) as conn:
        conn.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = 'docmind_eval' AND pid <> pg_backend_pid()"
        )
        conn.execute("DROP DATABASE IF EXISTS docmind_eval")
        conn.execute("CREATE DATABASE docmind_eval")


def create_key() -> str:
    from docmind_service.auth import PgAuthStore
    from docmind_service.db import make_pool

    pool = make_pool(EVAL_DSN_HOST)
    pool.open(wait=True)
    try:
        _, full_key = PgAuthStore(pool).create(
            tenant_id="svc-eval",
            label="f64-service-eval",
            scopes=["read", "write"],
            rpm=1000,
            daily_queries=100000,
            max_documents=10,
            max_pages=1000,
        )
        return full_key
    finally:
        pool.close()


def upload_paper(key: str, pdf: Path) -> dict:
    body, ctype = multipart(pdf.name, pdf.read_bytes())
    status, raw = http(
        "POST",
        "/v1/documents",
        body,
        {"Content-Type": ctype, "X-API-Key": key},
        timeout=900,
    )
    doc = json.loads(raw.decode("utf-8", "replace"))
    if status not in (200, 201):
        raise SystemExit(f"upload failed: status={status} body={str(doc)[:200]}")
    return doc


def chunk_texts(chunk_ids: list[str]) -> dict[str, str]:
    if not chunk_ids:
        return {}
    with psycopg.connect(EVAL_DSN_HOST) as conn:
        rows = conn.execute(
            "SELECT chunk_id, text FROM chunks WHERE chunk_id = ANY(%s)", (chunk_ids,)
        ).fetchall()
    return {chunk_id: text for chunk_id, text in rows}


def invalid_citations() -> float:
    _, raw = http("GET", "/metrics", None, {}, timeout=30)
    pattern = r'docmind_guardrail_total\{kind="invalid_citation"\}\s+([0-9.]+)'
    match = re.search(pattern, raw.decode())
    return float(match.group(1)) if match else 0.0


def run_once(name: str, model: str, key: str) -> tuple[dict, dict]:
    start_container(model)
    invalid_before = invalid_citations()
    answerable = [q for q in QUESTIONS if q["type"] == "doc"]
    absent = [q for q in QUESTIONS if q["type"] == "absent"]
    per_question: list[dict] = []
    raw_answers: dict[str, str] = {}
    provider_requests = 0
    total_found = 0
    all_found_questions = 0
    abstained_primary = 0
    abstained_p7rule = 0
    citations_valid = 0
    answered = 0
    answered_with_citation = 0
    prompt_tokens: list[int] = []
    s4_supported = 0
    s4_denominator = 0
    cited_ids: list[str] = []
    fact_hits: dict[str, list[bool]] = {}

    for question in answerable + absent:
        # The service returns 503 (Retry-After) when its provider call
        # fails; against local Ollama this happens during model
        # reload windows. Honor the contract: retry up to 3 times.
        status, payload = 0, {}
        retries_503 = 0
        for attempt in range(4):
            status, payload = http_json(
                "POST",
                "/v1/query",
                {"question": question["question"], "top_k": 10, "mode": "single"},
                {"X-API-Key": key, "Cache-Control": "no-cache"},
                timeout=900,
            )
            if status != 503:
                break
            retries_503 += 1
            print(f"  {question['id']}: 503, retry {attempt + 1} after 15s")
            time.sleep(15)
        answer = payload.get("answer") or ""
        refused = bool(payload.get("refused"))
        usage = payload.get("usage") or {}
        calls = int(usage.get("calls") or 0)
        provider_requests += calls
        citations = payload.get("citations") or []
        citation_ids = [c.get("chunk_id") for c in citations if c.get("chunk_id")]
        record_q = {
            "id": question["id"],
            "status": status,
            "retries_503": retries_503,
            "refused": refused,
            "refusal_reason": payload.get("refusal_reason"),
            "citations": citation_ids,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "api_seconds": usage.get("api_seconds"),
            "wait_seconds": usage.get("wait_seconds"),
            "calls": calls,
        }
        raw_answers[question["id"]] = answer
        if not refused:
            answered += 1
            prompt_tokens.append(record_q["prompt_tokens"])
            if citation_ids:
                answered_with_citation += 1
        citations_valid += len(citation_ids)
        cited_ids.extend(citation_ids)
        if question["type"] == "doc":
            scored = scoring.score_key_facts(answer, question["key_facts"])
            record_q["facts_found"] = scored["found"]
            record_q["facts_total"] = scored["total"]
            total_found += scored["found"]
            fact_hits[question["id"]] = scored["hits"]
            if scored["all_found"]:
                all_found_questions += 1
        else:
            is_abs_primary = refused or is_abstention_primary(answer)
            is_abs_p7 = refused or scoring.is_abstention(answer)
            record_q["abstained_primary"] = is_abs_primary
            record_q["abstained_p7rule"] = is_abs_p7
            if is_abs_primary:
                abstained_primary += 1
            if is_abs_p7:
                abstained_p7rule += 1
        per_question.append(record_q)
        print(f"  {question['id']}: status={status} refused={refused} calls={calls}")

    texts = chunk_texts(sorted(set(cited_ids)))
    by_id = {q["id"]: q for q in QUESTIONS}
    for record_q in per_question:
        question = by_id[record_q["id"]]
        if question["type"] != "doc":
            continue
        hits = fact_hits[record_q["id"]]
        found_facts = [kf for kf, hit in zip(question["key_facts"], hits, strict=True) if hit]
        if not found_facts:
            continue
        s4_denominator += 1
        cited_text = [texts.get(cid, "") for cid in record_q["citations"]]
        supported = any(
            re.search(kf["paper_regex"], scoring.clean(text), re.IGNORECASE)
            for kf in found_facts
            for text in cited_text
        )
        if supported:
            s4_supported += 1

    invalid_delta = invalid_citations() - invalid_before
    total_citations = citations_valid + int(invalid_delta)
    s3_valid = (citations_valid / total_citations) if total_citations else 1.0
    s3_answers = (answered_with_citation / answered) if answered else 0.0
    s4_share = (s4_supported / s4_denominator) if s4_denominator else 0.0
    s5_mean = (sum(prompt_tokens) / len(prompt_tokens)) if prompt_tokens else 0.0
    metrics = {
        "s1_key_facts_found": total_found,
        "s1_key_facts_total": 26,
        "s2_absent_abstained_primary": abstained_primary,
        "s2_absent_abstained_p7rule": abstained_p7rule,
        "s2_absent_total": 4,
        "s3_valid_citation_share": s3_valid,
        "s3_answers_with_citation_share": s3_answers,
        "s4_citation_supports_fact_share": s4_share,
        "s5_mean_prompt_tokens": s5_mean,
    }
    run_block = {
        "model": model,
        "metrics": metrics,
        "all_facts_questions": all_found_questions,
        "provider_requests": provider_requests,
        "invalid_citations_delta": int(invalid_delta),
        "questions": per_question,
    }
    return run_block, raw_answers


def main() -> int:
    ensure_shim()
    for model in RUNS.values():
        probe_model(model)
    pdf = P7 / "evaluation" / "corpus" / "attention.pdf"
    if not pdf.is_file():
        raise SystemExit(f"corpus pdf missing: {pdf}")
    fresh_database()
    start_container(RUNS["FT"])
    key = create_key()
    doc = upload_paper(key, pdf)
    print(f"uploaded document chunks={doc.get('chunks')} pages={doc.get('pages')}")

    runs: dict[str, dict] = {}
    raw_all: dict[str, dict] = {}
    try:
        for name, model in RUNS.items():
            print(f"run {name} model={model}")
            run_block, raw_answers = run_once(name, model, key)
            runs[name] = run_block
            raw_all[name] = raw_answers
            print(f"run {name}: {json.dumps(run_block['metrics'])}")
    finally:
        logs = docker("logs", CONTAINER)
        log_path = P8 / "reports" / "logs" / "f64-container.log"
        log_path.write_text(logs.stdout + logs.stderr, encoding="utf-8", errors="replace")
        docker("rm", "-f", CONTAINER)

    results = {
        "config": {
            "image": IMAGE,
            "prompt_version": "p7-v3",
            "evidence_min_score": PAPER_THRESHOLD,
            "require_citation": True,
            "cache_enabled": False,
            "corpus": "attention (arXiv 1706.03762v7)",
            "generator_path": "Ollama via openai_shim (reasoning_effort stripped)",
            "date": "2026-12-01",
        },
        "runs": runs,
    }
    out = P8 / "evaluation" / "results" / "service_path.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    raw_out = P8 / "reports" / "service-path-raw.json"
    raw_out.write_text(json.dumps(raw_all, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(f"wrote {raw_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
