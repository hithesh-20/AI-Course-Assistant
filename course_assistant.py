"""Main AI Course Assistant - integrates all components."""
import os
import glob
from typing import List, Dict, Any, Optional
from text_processor import TextProcessor, process_course_file
from embeddings import EmbeddingManager, create_embedding_manager
from llm_handler import LLMAssistant, create_assistant
import config


class AICourseAssistant:
    """Main AI Course Assistant class."""
    
    def __init__(self, use_local: Optional[bool] = None):
        self.text_processor = TextProcessor(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP
        )
        self.embedding_manager = create_embedding_manager()
        self.llm_assistant = create_assistant()
        self.is_ready = False
    
    def load_course_materials(self, course_dir: Optional[str] = None) -> int:
        """Load all course materials from a directory."""
        course_dir = course_dir or config.COURSE_DATA_PATH
        
        if not os.path.exists(course_dir):
            os.makedirs(course_dir, exist_ok=True)
            return 0
        
        all_docs = []
        
        # Process all supported file types
        for file_type in ['pdf', 'txt', 'md', 'docx']:
            pattern = os.path.join(course_dir, f'*.{file_type}')
            for file_path in glob.glob(pattern):
                try:
                    docs = process_course_file(file_path, file_type)
                    all_docs.extend(docs)
                    print(f"Processed: {file_path} ({len(docs)} chunks)")
                except Exception as e:
                    print(f"Error processing {file_path}: {e}")
        
        # Build vector index
        self.embedding_manager.build_index(all_docs)
        self.is_ready = True
        
        return len(all_docs)
    
    def ask_question(self, question: str) -> Dict[str, Any]:
        """Ask a question about the course materials."""
        if not self.is_ready:
            return {
                "answer": "Course materials not loaded. Please load materials first.",
                "sources": [],
                "error": "No course data available"
            }
        
        # Search for relevant context
        context_docs = self.embedding_manager.search(question, k=5)
        
        if not context_docs:
            return {
                "answer": "I couldn't find relevant information in the course materials.",
                "sources": [],
                "error": "No relevant context found"
            }
        
        # Generate answer
        answer = self.llm_assistant.generate_answer(question, context_docs)
        
        return {
            "answer": answer,
            "sources": [doc['metadata'] for doc in context_docs],
            "context_found": len(context_docs)
        }
    
    def get_summary(self, topic: Optional[str] = None) -> str:
        """Get a summary of course materials or specific topic."""
        if not self.is_ready:
            return "Course materials not loaded. Please load materials first."
        
        # Get relevant documents
        if topic:
            context_docs = self.embedding_manager.search(topic, k=10)
        else:
            context_docs = self.embedding_manager.documents[:10]
        
        if not context_docs:
            return "No course content available to summarize."
        
        # Combine content for summarization
        content = "\n\n".join([doc['content'] if isinstance(doc, dict) else doc.page_content 
                              for doc in context_docs[:5]])
        
        return self.llm_assistant.summarize_course(content, 
            focus_topics=[topic] if topic else None)
    
    def get_quiz(self, topics: Optional[List[str]] = None, num_questions: int = 5) -> List[Dict[str, Any]]:
        """Generate quiz questions on topics."""
        if not topics:
            topics = self._extract_topics()
        
        return self.llm_assistant.generate_quiz(topics, num_questions)
    
    def _extract_topics(self) -> List[str]:
        """Extract main topics from loaded course materials."""
        topics = set()
        for doc in self.embedding_manager.documents[:20]:
            content = doc['content'] if isinstance(doc, dict) else doc.page_content
            keywords = self.text_processor.extract_keywords(content, top_k=5)
            topics.update(keywords)
        return list(topics)[:10]
    
    def get_related_questions(self, query: str) -> List[str]:
        """Get suggestions for related questions."""
        if not self.is_ready:
            return []
        
        context_docs = self.embedding_manager.search(query, k=3)
        
        suggestions = [
            f"Can you explain {query} in more detail?",
            f"What are the practical applications of {query}?",
            f"How does {query} relate to other concepts?",
            f"What are common misconceptions about {query}?",
            f"What are the key takeaways for {query}?"
        ]
        
        return suggestions[:3]


# Create singleton instance
assistant_instance: Optional[AICourseAssistant] = None


def get_assistant() -> AICourseAssistant:
    """Get or create the assistant instance."""
    global assistant_instance
    if assistant_instance is None:
        assistant_instance = AICourseAssistant()
    return assistant_instance