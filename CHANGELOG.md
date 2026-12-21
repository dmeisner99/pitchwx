# Changelog

All notable changes to PitchWX are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

- Hardened `.gitignore` to exclude local pulls (`data_out/`, `pitchwx_*/`,
  `pitchwx_*.zip`, `notebooks/*.zip`) and generated outputs (`outputs/*.parquet`,
  `outputs/*.txt`, `outputs/*.png`).
- Preserve an unknown roof state (`None` / `<NA>`) instead of treating a missing MLB
  feed condition as an open roof; retractable-roof pitches remain blank without on-site
  observations. Notebook pull scripts now emit blank `roof_closed` when the condition is
  missing.
