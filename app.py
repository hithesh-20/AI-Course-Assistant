"""Flask web API for AI Course Assistant."""
import os
from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename

# Import config with handling
try:
    import config
except ImportError:
    # Fallback configuration
    class config:
        FLASK_HOST = "0.0.0.0"
        FLASK_PORT = 5000
        FLASK_DEBUG = True
        COURSE_DATA_PATH = "./course_data"
        USE_LOCAL_MODELS = True
        VECTOR_STORE_PATH = "./vector_store"
        CHUNK_SIZE = 500
        CHUNK_OVERLAP = 50

# Import course assistant with handling
try:
    from course_assistant import get_assistant
except ImportError:
    get_assistant = None

ALLOWED_EXTENSIONS = {'pdf', 'txt', 'md', 'docx'}

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024


def allowed_file(filename):
    """Check if file has allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>AI Course Assistant</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
        .container { background: #f5f5f5; padding: 20px; border-radius: 10px; margin: 10px 0; }
        input, textarea, button { padding: 10px; margin: 5px; width: 100%; box-sizing: border-box; }
        button { background: #007bff; color: white; border: none; cursor: pointer; }
        button:hover { background: #0056b3; }
        .response { background: white; padding: 15px; border-radius: 5px; margin-top: 10px; }
    </style>
</head>
<body>
    <h1>🎓 AI Course Assistant</h1>
    
    <div class="container">
        <h3>Ask a Question</h3>
        <textarea id="question" rows="3" placeholder="Ask about your course materials..."></textarea>
        <button onclick="askQuestion()">Get Answer</button>
        <div id="answer" class="response"></div>
    </div>
    
    <div class="container">
        <h3>Get Summary</h3>
        <input type="text" id="topic" placeholder="Topic (optional)">
        <button onclick="getSummary()">Summarize</button>
        <div id="summary" class="response"></div>
    </div>

    <script>
        async function askQuestion() {
            const question = document.getElementById('question').value;
            const response = await fetch('/api/question', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({question})
            });
            const result = await response.json();
            document.getElementById('answer').innerHTML = '<p><strong>Answer:</strong> ' + result.answer + '</p>';
        }
        
        async function getSummary() {
            const topic = document.getElementById('topic').value;
            const response = await fetch('/api/summary', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({topic: topic || null})
            });
            const result = await response.json();
            document.getElementById('summary').textContent = result.summary;
        }
    </script>
</body>
</html>
'''


@app.route('/')
def index():
    """Render main page."""
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/question', methods=['POST'])
def ask():
    """Ask a question about course materials."""
    data = request.get_json() or {}
    question = data.get('question', '')
    
    if get_assistant is None:
        return jsonify({"answer": "Assistant not loaded. Install required packages: pip install -r requirements.txt"})
    
    assistant = get_assistant()
    
    if not assistant.is_ready:
        assistant.load_course_materials()
    
    result = assistant.ask_question(question)
    return jsonify(result)


@app.route('/api/summary', methods=['POST'])
def summarize():
    """Get summary of course materials."""
    data = request.get_json() or {}
    topic = data.get('topic')
    
    if get_assistant is None:
        return jsonify({"summary": "Assistant not loaded. Install required packages."})
    
    assistant = get_assistant()
    summary = assistant.get_summary(topic)
    return jsonify({"summary": summary})


if __name__ == '__main__':
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=config.FLASK_DEBUG)