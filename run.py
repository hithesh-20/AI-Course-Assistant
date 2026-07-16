#!/usr/bin/env python3
"""Simple runner script for AI Course Assistant."""
import os

# Set environment to use local models (no API key required)
os.environ['USE_LOCAL_MODELS'] = 'true'

# Run the Flask app
from app import app
import config

if __name__ == '__main__':
    print("🚀 Starting AI Course Assistant...")
    print(f"📍 Server running at http://{config.FLASK_HOST}:{config.FLASK_PORT}")
    print("💡 Using local models (no OpenAI API key required)")
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=config.FLASK_DEBUG)