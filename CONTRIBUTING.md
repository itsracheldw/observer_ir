# Contributing

1. Create a branch, install with `make setup`, and install the pre-commit hook (`pre-commit install`).
2. Keep real data out of git: the Observer tables, transcripts, dictionary, labels and run files stay on approved
   storage. `scripts/check_no_notes.py` blocks data files and copied record text.
3. Run `make test` and `make all-fixtures` before opening a pull request; CI runs the tests and the privacy check.
4. Settings go in `config/config.yaml`, not in code. Changes to the evaluation after the `eval-protocol-v1` tag
   are recorded as deviations in `docs/MASTERPLAN.md`.
5. Outputs hold visit IDs and numbers only; never paste record text into issues, commits or docs.
