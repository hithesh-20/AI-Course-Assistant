"""Text processing and NLP utilities for AI Course Assistant."""
import re
import nltk
from typing import List, Dict, Optional
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

# Create a simple Document class if langchain doesn't have it
try:
    from langchain.docstore.document import Document
except ImportError:
    try:
        from langchain.schema import Document
    except ImportError:
        try:
            from langchain_core.documents import Document
        except ImportError:
            # Simple fallback Document class
            class Document:
                """Simple Document class for storing text and metadata."""
                def __init__(self, page_content: str = "", metadata: dict = None):
                    self.page_content = page_content
                    self.metadata = metadata or {}

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

from nltk.corpus import stopwords
try:
    from nltk.tokenize import sent_tokenize, word_tokenize
except ImportError:
    # For newer NLTK versions
    from nltk.tokenize import word_tokenize
    try:
        from nltk.tokenize import sent_tokenize
    except ImportError:
        # Fallback for sent_tokenize
        def sent_tokenize(text):
            import re
            sentences = re.split(r'(?<=[.!?]) +', text)
            return [s.strip() for s in sentences if s.strip()]


class TextProcessor:
    """Handles text preprocessing and chunking for course content."""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.stop_words = set(stopwords.words('english'))
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?;:\-\'\"]', ' ', text)
        # Fix spacing around punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        return text.strip()
    
    def extract_keywords(self, text: str, top_k: int = 10) -> List[str]:
        """Extract important keywords from text."""
        words = word_tokenize(text.lower())
        words = [w for w in words if w.isalpha() and w not in self.stop_words and len(w) > 2]
        freq_dist = nltk.FreqDist(words)
        return [word for word, _ in freq_dist.most_common(top_k)]
    
    def summarize_text(self, text: str, num_sentences: int = 3) -> str:
        """Generate a simple extractive summary."""
        sentences = sent_tokenize(text)
        if len(sentences) <= num_sentences:
            return text
        
        # Score sentences based on keyword frequency
        keywords = set(self.extract_keywords(text, top_k=20))
        
        sentence_scores = []
        for sentence in sentences:
            score = sum(1 for word in word_tokenize(sentence.lower()) if word in keywords)
            sentence_scores.append((sentence, score))
        
        # Get top sentences
        top_sentences = sorted(sentence_scores, key=lambda x: x[1], reverse=True)[:num_sentences]
        return ' '.join([s[0] for s in top_sentences])
    
    def chunk_document(self, text: str, metadata: Optional[Dict] = None) -> List[Document]:
        """Split document into chunks for vector storage."""
        cleaned_text = self.clean_text(text)
        docs = self.text_splitter.create_documents(
            [cleaned_text],
            metadatas=[metadata or {}]
        )
        return docs
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities (simple pattern-based approach)."""
        entities = {
            'topics': [],
            'definitions': [],
            'examples': [],
            'dates': []
        }
        
        # Extract potential topic headings (markdown or capitalized)
        topic_pattern = r'^(?:#{1,3}\s*)?([A-Z][^\n:]{3,50})(?::|$)'
        entities['topics'] = re.findall(topic_pattern, text, re.MULTILINE)
        
        # Extract definitions (sentences with "is defined as", "means", "=")
        def_pattern = r'([^.]*(?:is defined as|means|:=|equals?|refers to)[^.]*)'
        entities['definitions'] = re.findall(def_pattern, text, re.IGNORECASE)
        
        # Extract examples (lines starting with "e.g." or "Example:")
        example_pattern = r'(?:e\.g\.|Example:)\s*([^\n]+)'
        entities['examples'] = re.findall(example_pattern, text, re.IGNORECASE)
        
        # Extract dates (years, dates)
        date_pattern = r'\b(?:\d{4}|[A-Z][a-z]+ \d{1,2},? \d{4}|January|February|March|April|May|June|July|August|September|October|November|December)\s*\d{0,4}\b'
        entities['dates'] = re.findall(date_pattern, text)
        
        return {k: list(set(v)) for k, v in entities.items()}


def process_course_file(file_path: str, file_type: str) -> List[Document]:
    """Process different course file types and return chunks."""
    processor = TextProcessor()
    
    if file_type == 'pdf':
        import PyPDF2
        with open(file_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            text = '\n'.join(page.extract_text() for page in reader.pages)
    
    elif file_type == 'docx':
        import docx
        doc = docx.Document(file_path)
        text = '\n'.join(paragraph.text for paragraph in doc.paragraphs)
    
    elif file_type == 'txt':
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
    
    elif file_type == 'md':
        import markdown
        import bs4
        with open(file_path, 'r', encoding='utf-8') as f:
            md_text = f.read()
        html = markdown.markdown(md_text)
        soup = bs4.BeautifulSoup(html, 'html.parser')
        text = soup.get_text()
    
    else:
        raise ValueError(f"Unsupported file type: {file_type}")
    
    metadata = {
        'source': file_path,
        'file_type': file_type,
        'keywords': processor.extract_keywords(text)[:5]
    }
    
    return processor.chunk_document(text, metadata)