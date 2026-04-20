# Contributing to PyAgents

Thank you for your interest in contributing to PyAgents! Here's how to get started.

## Development Setup

```bash
git clone https://github.com/abhishekjain/pyagents.git
cd pyagents
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest
```

## Code Style

We use `ruff` for linting and `mypy` for type checking:

```bash
ruff check src/
ruff format src/
mypy src/
```

## Pull Requests

1. Fork the repo and create a feature branch
2. Write tests for any new functionality
3. Ensure all tests pass and linting is clean
4. Submit a PR with a clear description of the changes

## Reporting Issues

Please use GitHub Issues to report bugs or request features. Include:
- Python version
- PyAgents version
- Steps to reproduce
- Expected vs. actual behavior
