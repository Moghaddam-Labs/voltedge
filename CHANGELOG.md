# Changelog

All notable changes to VoltEdge are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A diagram in the README showing how VoltEdge fits together, with a line of code behind every arrow. Bezel Diagram draws it from `bezel-diagram.yml`, redraws it when that file changes, and leaves a comment on a pull request when it may be out of date.
- CI can now be started by hand from the Actions tab. The diagram workflow also uses this to check the pictures it commits.

### Fixed

- The AI assistant now works with an API key. It never sent the key to Anthropic, and asked for a Claude model that was retired in June 2026.
- The assistant reads the same database as the dashboard. Before, it looked for files that only exist after running the ingestion pipeline, so it found no data.
- The assistant can now see anomalies, and compares each period with the one before. The comparison always said "stable" because it looked at an empty window.
- The assistant knows today's date, so it can answer questions about "last Thursday".
- When the assistant can't answer, the dashboard says why instead of asking for an API key that's already set.
- The README gives the right number of demo readings: 8,640, not about 34,000.

### Changed

- The assistant uses Claude Sonnet 5.6. Set `VOLTEDGE_AI_MODEL` to use another model.

## [0.1.1] - 2026-12-03

### Fixed

- CD workflow no longer fails when deploy secrets are missing. The Docker image push and Elastic Beanstalk deploy now skip with a clear notice when the AWS secrets aren't set, and the Slack notification only runs when a webhook is configured.
- Staging builds now use `GITHUB_SHA` for the version hash, because `git rev-parse` previously ran without a checkout.

### Changed

- The CD deploy job now has a fixed name, so skipped runs no longer show raw expression text.
- Workflow tests cover the new secret checks and the jobs that need AWS secrets.

## [0.1.0] - 2026-11-04

First tagged release of the VoltEdge energy intelligence platform.

### Added

- Real-time energy monitoring dashboard across multiple sites (Plotly Dash, Bootstrap 5).
- Anomaly detection with a per-site isolation-forest model, with evaluation and scoring of raw readings.
- Causal AI root-cause analysis using the PC algorithm, with quantified causal strength scores.
- ESG reporting: Scope 2 emissions (location and market-based), GRI 302-1 and carbon intensity, to support CSRD reporting.
- Plain-English AI assistant powered by Anthropic Claude.
- CSV export of consumption and emissions data.
- FastAPI service with JWT authentication and role-based access control.
- CI pipeline: lint and format, type check, tests on Python 3.11 and 3.12, LSTM model tests, package build, Docker smoke test and Bandit security scan.
- CD pipeline for AWS (ECR and Elastic Beanstalk), plus Railway and Render deployment configs.
- README banner and screenshots.

### Changed

- Licence switched to a proprietary licence.
- CSRD wording softened to "supports CSRD reporting".

### Fixed

- NaN values in the rolling standard deviation that broke LSTM training on CI.
- Simulator test made repeatable.
- Lint, security scan and packaging issues, so CI passes.

[Unreleased]: https://github.com/Moghaddam-Labs/voltedge/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/Moghaddam-Labs/voltedge/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Moghaddam-Labs/voltedge/releases/tag/v0.1.0
