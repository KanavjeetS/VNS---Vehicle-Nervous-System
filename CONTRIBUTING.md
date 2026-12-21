# Contributing to VNS: Vehicle Nervous System

First off, thank you for considering contributing to VNS! It's people like you that make digital twin technology easier to create and useful for every developer.

## 🤝 Code of Conduct

By participating in this project, you are expected to uphold our Code of Conduct:
-   Use welcoming and inclusive language.
-   Be respectful of differing viewpoints and experiences.
-   Gracefully accept constructive criticism.
-   Focus on what is best for the community.
-   Show empathy towards other community members.

## 🛠️ How Can I Contribute?

### Reporting Bugs
This section guides you through submitting a bug report.
-   **Use a clear and descriptive title** for the issue to identify the problem.
-   **Describe the exact steps which reproduce the problem** in as many details as possible.
-   **Provide specific examples** to demonstrate the steps.

### Suggesting Enhancements
This section guides you through submitting an enhancement suggestion, including completely new features and minor improvements to existing functionality.
-   **Use a clear and descriptive title** for the issue to identify the suggestion.
-   **Provide a step-by-step description of the suggested enhancement** in as many details as possible.
-   **Explain why this enhancement would be useful** to most VNS users.

### Pull Requests
-   Fill in the required template
-   Do not include issue numbers in the PR title
-   Include screenshots and animated GIFs in your pull request whenever possible.
-   Follow the Python and TypeScript style guides.

## 💻 Development Setup

1.  **Clone the repo**: `git clone https://github.com/KanavjeetS/VNS---Vehicle-Nervous-System.git`
2.  **Install the locked environment** (needs [uv](https://docs.astral.sh/uv/)): `make setup`
3.  **Optional, for experiments**: `make data` downloads NASA C-MAPSS into `data/raw/` and checks SHA-256 checksums.

## 🧪 Testing

-   `make check` runs ruff, `mypy --strict` and pytest with coverage. Tests use a small synthetic dataset, so no download is needed.
-   `make audit` scans the locked dependencies for known vulnerabilities.
-   If you change the pipeline or a model, re-run `make results` and commit the updated `results/` files with your change. Never edit numbers in the README by hand.

Thank you for your contribution!
