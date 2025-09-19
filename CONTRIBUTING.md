# Contributing to E2E Facility Layout Planning LLMOps

Thank you for your interest in contributing to this project! This document provides guidelines for contributing.

## Code of Conduct

Please be respectful and professional in all interactions. We're committed to providing a welcoming and inclusive experience for everyone.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/e2e-flp-llmops.git`
3. Create a virtual environment: `python -m venv venv`
4. Activate the environment: `source venv/bin/activate` (Linux/Mac) or `venv\Scripts\activate` (Windows)
5. Install dependencies: `pip install -r requirements.txt`
6. Install development dependencies: `pip install -e .[dev]`

## Development Guidelines

### Code Style

- Follow Google Python Style Guide
- Use English for all code, comments, and documentation
- Maximum line length: 80 characters
- Use descriptive variable and function names
- Include comprehensive docstrings for all functions and classes

### Code Quality Tools

Before submitting a pull request, ensure your code passes:

```bash
# Format code
black MCP/
isort MCP/

# Lint code
flake8 MCP/

# Type checking
mypy MCP/

# Run tests
pytest
```

### Commit Messages

Use clear, descriptive commit messages:
- Use the imperative mood ("Add feature" not "Added feature")
- First line should be 50 characters or less
- Include more detailed explanations in the body if needed

Example:
```
Add optimization visualization feature

- Implement matplotlib-based layout plotting
- Add HTTP server for serving generated plots
- Include optimization history tracking
```

## Pull Request Process

1. Create a feature branch: `git checkout -b feature/amazing-feature`
2. Make your changes following the development guidelines
3. Add or update tests as appropriate
4. Update documentation if needed
5. Ensure all tests pass and code quality checks succeed
6. Push to your fork: `git push origin feature/amazing-feature`
7. Create a pull request with a clear description of your changes

## Reporting Issues

When reporting issues, please include:
- Python version
- Operating system
- Steps to reproduce the issue
- Expected behavior
- Actual behavior
- Any error messages or logs

## Feature Requests

We welcome feature requests! Please:
- Check if a similar request already exists
- Provide a clear description of the feature
- Explain the use case and benefits
- Consider contributing the implementation yourself

## Questions

For questions about usage or contributing, feel free to:
- Open an issue with the "question" label
- Start a discussion in the repository

Thank you for contributing!