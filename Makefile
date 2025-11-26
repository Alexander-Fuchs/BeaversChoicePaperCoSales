.PHONY: format check install-hooks install

# Ensure pyenv is activated
check-pyenv:
	@if [ -z "$$VIRTUAL_ENV" ]; then \
		echo "⚠️  No virtual environment detected! Please activate a pyenv virtual environment first."; \
		exit 1; \
	fi

# Install dependencies and set up pre-commit hooks
install: check-pyenv
	@echo "📦 Installing dependencies..."
	pip install -r requirements.txt
	@echo "🔧 Setting up pre-commit hooks..."
	pre-commit install
	@echo "✅  Setup complete!"

# Install pre-commit hooks
install-hooks: check-pyenv
	pre-commit install

# Format code
format: check-pyenv
	@echo "🧹 Formatting code..."
	black .
	ruff check . --fix
	@echo "✨  Done formatting!"

# Check code without formatting
check: check-pyenv
	@echo "🔍 Checking code..."
	black . --check
	ruff check .
	mypy .
	@echo "✅ All checks passed!"