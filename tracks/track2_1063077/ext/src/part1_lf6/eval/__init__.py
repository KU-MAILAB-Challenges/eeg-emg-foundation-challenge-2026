"""Frozen evaluation protocol for Track 02 (metrics, streaming evaluator, splits, leakage checks).

Everything in this package is protocol: changing it changes what every score means. Edits require explicit
human approval (see CLAUDE.md). Scores are always recomputed from saved predictions via ``eval.metrics``.
"""
PROTOCOL_VERSION = "2026-10-14.1"
