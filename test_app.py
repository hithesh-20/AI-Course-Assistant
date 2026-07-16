#!/usr/bin/env python3
"""Quick test script to verify the AI Course Assistant is working."""
import os
os.environ['USE_LOCAL_MODELS'] = 'true'

from course_assistant import get_assistant

# Create and load the assistant
assistant = get_assistant()
print("Loading course materials...")
num_chunks = assistant.load_course_materials()
print(f"Loaded {num_chunks} chunks from course materials")

# Test question
question = "What is machine learning?"
print(f"\nQuestion: {question}")
result = assistant.ask_question(question)
answer = result.get('answer', 'N/A')
print(f"\nAnswer: {answer[:500] if len(answer) > 500 else answer}")
print(f"\nContext found: {result.get('context_found', 0)} sources")