# Security policy

## Supported versions

This repository is a research project. The `main` branch is the only
supported version.

## Reporting a vulnerability

If you find a security issue, please report it by opening a GitHub
issue in this repository (do not include any secret, token or credential
in the report). The maintainer will acknowledge it and decide on a fix.

## Secrets

This project never commits secrets. API keys and tokens live only in
the untracked `.env` file on the maintainer's machine and in the
Hugging Face and GitHub dashboards. If you find a value that looks like
a token or key in this repository, treat it as compromised, report it
as above, and do not reuse it.

## Dependencies

Dependencies are pinned in `requirements.txt` and `requirements-ci.txt`.
Dependabot is configured (`.github/dependabot.yml`) to propose updates
for the GitHub Actions workflows and the CI requirements file.
