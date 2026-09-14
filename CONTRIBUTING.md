# Contributing to Observer IR

Thanks for your interest in contributing. This project is developed as part of
the Penn Engineering CIS 5980 AI Capstone, but issues, suggestions, and pull
requests are welcome. By participating, you agree to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Data handling — read this first

This project uses clinical visit data (transcripts, EHR entries, diagnosis
codes) from a research lab under a data use agreement. Before contributing
anything that touches data:

- **Never commit real patient records, transcripts, EHR excerpts, or any
  identifiable clinical data** to this repository, an issue, a pull request,
  or a commit message.
- Use synthetic, de-identified, or clearly-marked sample data for tests,
  fixtures, and examples.
- Keep any real data paths, credentials, or connection strings out of version
  control — use environment variables (see `.gitignore` for ignored patterns
  like `.env` and `data/`).
- If you're unsure whether something is safe to commit, ask before pushing.

## Getting started

```bash
git clone https://github.com/itsracheldw/observer_ir.git
cd observer_ir
python -m venv .venv
source .venv/bin/activate
pip install -e . -r requirements-dev.txt
```

Run the test suite:

```bash
pytest
```

## Workflow

1. Check open issues (or open a new one) before starting nontrivial work, so
   effort isn't duplicated.
2. Create a branch off `main`: `git checkout -b <short-description>`.
3. Make your change, adding or updating tests where it makes sense.
4. Make sure `pytest` passes locally.
5. Open a pull request against `main` describing what changed and why.
6. Address review feedback; a maintainer will merge once CI is green.

## Issues

When filing an issue, include:

- What you expected vs. what happened
- Steps to reproduce, if applicable
- Relevant logs or error output (with any sensitive data redacted)

Use the existing [issue labels](https://github.com/itsracheldw/observer_ir/labels)
to categorize the issue where you can (e.g. `bug`, `enhancement`, `retrieval`,
`evaluation`, `data-privacy`).

## Code style

- Keep functions small and focused; prefer clarity over cleverness.
- Add type hints for new public functions where practical.
- Avoid adding dependencies for something a few lines of code can do.
- Write a docstring or comment only when the *why* isn't obvious from the code.

## Commit messages

Use short, imperative-mood summaries (e.g. `Add BM25 baseline retriever`)
with additional context in the body if needed.

## Questions

Open a [discussion or issue](https://github.com/itsracheldw/observer_ir/issues),
or reach out to the maintainers directly.
