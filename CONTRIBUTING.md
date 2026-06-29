# Contributing to Claim Verification System

Thank you for your interest in contributing to the Multi-Modal Damage Claim Verification System! We welcome contributions from developers, ML engineers, and researchers.

Follow these guidelines to set up your environment, contribute code, and submit pull requests.

## Development Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/adarshraj5206/hackerrank-orchestrate-june26.git
   cd hackerrank-orchestrate-june26
   ```

2. **Create a Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**:
   Copy `.env.example` to `.env` and fill in your VLM API credentials (e.g. OpenAI/Gemini keys):
   ```bash
   cp .env.example .env
   ```

## Development Workflow

1. **Create a Feature Branch**:
   Create a branch descriptive of your changes:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Follow Coding Standards**:
   - Write clean, modular, and reusable Python code.
   - Use type hints and docstrings for functions/classes.
   - Run formatting/linting where applicable.

3. **Verify Execution**:
   Verify that your modifications do not break the main runner or the evaluation framework:
   ```bash
   python code/main.py --sample --limit 1
   python code/evaluation/main.py --limit 1
   ```

4. **Commit & Push**:
   Keep commit messages descriptive and structured:
   ```bash
   git add .
   git commit -m "Add feature/fix: descriptive summary of change"
   git push origin feature/your-feature-name
   ```

5. **Open a Pull Request (PR)**:
   Submit a PR against the `main` branch with a clear explanation of what the change accomplishes, how you tested it, and the results.
