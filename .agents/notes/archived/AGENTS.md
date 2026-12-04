# AGENTS.md — Archived Agent Notes

Files sealed in [manifest.sha256](manifest.sha256) are permanently frozen historical snapshots, not current authority.

- Never edit, reformat, move, or delete a sealed file.
- Seal newly archived files with `${DEVCRAFT_HOME:-$HOME/.local/share/devcraft}/gates/check-docs.sh --seal`.
- Do not repair outbound links inside archived files.
