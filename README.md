# 🎓 AI Course Assistant

An AI-powered learning support system using Natural Language Processing (NLP) and Large Language Models (LLM) to help students understand course materials.

## Features

- **Document Processing**: Support for PDF, TXT, Markdown, and DOCX files
- **Semantic Search**: Find relevant content using embeddings
- **Q&A Interface**: Ask questions and get answers based on course materials
- **Summarization**: Generate summaries of topics or entire courses
- **Quiz Generation**: Create practice questions on course topics
- **Web Interface**: Easy-to-use web UI built with Flask
- **Multiple Backends**: Works with OpenAI API or local models

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up Environment

Create a `.env` file:
```bash
cp .env.example .env
```

Edit `.env` to configure:
- `OPENAI_API_KEY` - Your OpenAI API key (optional, for cloud mode)
- `USE_LOCAL_MODELS=false` - Set to `true` to use local models

### 3. Add Course Materials

Place your course files in the `course_data/` directory:
- PDF files (.pdf)
- Text files (.txt)
- Markdown files (.md)
- Word documents (.docx)

### 4. Run the Application

```bash
python app.py
```

Visit http://localhost:5000 to use the web interface.

## Project Structure

```
ai-course-assistant/
├── app.py              # Flask web application
├── config.py           # Configuration settings
├── embeddings.py       # Embedding and vector store management
├── llm_handler.py      # LLM integration for Q&A
├── text_processor.py   # NLP text processing utilities
├── course_assistant.py # Main assistant orchestrator
├── requirements.txt    # Python dependencies
├── .env.example        # Environment template
└── README.md           # This file
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web interface |
| `/api/upload` | POST | Upload course materials |
| `/api/load` | POST | Load all course materials |
| `/api/question` | POST | Ask a question |
| `/api/summary` | POST | Get course summary |
| `/api/quiz` | POST | Generate quiz questions |
| `/api/topics` | GET | Get available topics |

### Example API Usage

```python
# Ask a question
response = requests.post('http://localhost:5000/api/question', 
    json={'question': 'What is machine learning?'})
print(response.json()['answer'])

# Get summary
response = requests.post('http://localhost:5000/api/summary',
    json={'topic': 'neural networks'})

# Generate quiz
response = requests.post('http://localhost:5000/api/quiz',
    json={'num_questions': 5})
```

## Configuration Options

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | "" | Your OpenAI API key |
| `OPENAI_MODEL` | "gpt-3.5-turbo" | OpenAI model to use |
| `USE_LOCAL_MODELS` | "false" | Use local models instead |
| `LOCAL_EMBEDDING_MODEL` | "all-MiniLM-L6-v2" | Local embedding model |
| `LOCAL_LLM_MODEL` | "microsoft/DialoGPT-medium" | Local LLM model |
| `CHUNK_SIZE` | 500 | Text chunk size for processing |
| `CHUNK_OVERLAP` | 50 | Chunk overlap for context |

## Use Cases

1. **Study Helper**: Upload lecture notes and ask questions
2. **Exam Prep**: Generate quizzes on course topics
3. **Concept Clarification**: Get detailed explanations on difficult topics
4. **Content Review**: Summarize entire courses or specific sections

## Troubleshooting

- **No course data**: Make sure files are in `course_data/` directory
- **API errors**: Check your OpenAI API key in `.env`
- **Slow performance**: First run will download models (local mode)