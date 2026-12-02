# CPU verification image: runs the test suite and the evidence checks
# against the committed result files. No GPU, no model download.
FROM python:3.10-slim
WORKDIR /repo
COPY requirements-ci.txt .
RUN pip install --no-cache-dir -r requirements-ci.txt
COPY . .
CMD ["sh", "-c", "python -m pytest -q && python scripts/check_gates.py --verify-freeze && python scripts/sync_readme.py --check && python scripts/check_claims.py && python scripts/check_vendor.py --offline"]
