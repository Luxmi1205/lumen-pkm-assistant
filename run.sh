
#!/bin/bash
set -e

# Always start from the project directory
cd "$(dirname "$0")"

# Activate the project's virtual environment
source .venv/bin/activate

# Check that the Groq API key is configured
if [ ! -f .streamlit/secrets.toml ]; then
    echo "ERROR: .streamlit/secrets.toml is missing."
    echo "Create it using secrets.toml.example."
    exit 1
fi

# Start the Streamlit application
streamlit run app.py
