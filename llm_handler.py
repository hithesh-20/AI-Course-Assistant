"""LLM integration for question answering and course assistance."""
from typing import List, Dict, Any, Optional
import config


class LLMAssistant:
    """Handles LLM interactions for course Q&A."""
    
    def __init__(self, use_local: Optional[bool] = None):
        self.use_local = use_local if use_local is not None else config.USE_LOCAL_MODELS
        self.client = None
        self.local_model = None
        self.local_tokenizer = None
        
        if self.use_local:
            self._load_local_model()
        else:
            self._load_openai_client()
    
    def _load_openai_client(self):
        """Load OpenAI client."""
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        except ImportError:
            print("OpenAI not available, falling back to local model")
            self._load_local_model()
    
    def _load_local_model(self):
        """Load local LLM model for inference."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
            
            model_name = config.LOCAL_LLM_MODEL
            self.local_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.local_model = AutoModelForCausalLM.from_pretrained(model_name)
        except ImportError as e:
            print(f"Could not load local model: {e}")
            print("Will use simple fallback responses")
    
    def generate_answer(self, query: str, context_docs: List[Dict[str, Any]]) -> str:
        """Generate answer based on query and context."""
        context = "\n\n".join([
            f"Context {i+1}:\n{doc['content']}" 
            for i, doc in enumerate(context_docs[:3])
        ])
        
        prompt = self._create_prompt(query, context)
        
        if self.local_model and self.local_tokenizer:
            return self._generate_local(prompt)
        elif self.client:
            return self._generate_openai(prompt)
        else:
            return self._generate_fallback(query, context_docs)
    
    def _create_prompt(self, query: str, context: str) -> str:
        """Create a well-structured prompt for the LLM."""
        return f"""You are an AI Course Assistant. Your job is to help students understand course material.

Context from course materials:
{context}

Student question: {query}

Instructions:
1. Answer based ONLY on the provided context
2. Be clear, educational, and helpful
3. If the context doesn't contain enough information, say so
4. Provide examples when helpful
5. Keep your answer concise but thorough

Answer:"""
    
    def _generate_openai(self, prompt: str) -> str:
        """Generate response using OpenAI API."""
        response = self.client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[{"role": "system", "content": prompt}],
            max_tokens=config.MAX_TOKENS,
            temperature=config.TEMPERATURE
        )
        return response.choices[0].message.content
    
    def _generate_local(self, prompt: str) -> str:
        """Generate response using local model."""
        import torch
        
        inputs = self.local_tokenizer.encode(prompt, return_tensors="pt", max_length=1024, truncation=True)
        
        with torch.no_grad():
            outputs = self.local_model.generate(
                inputs,
                max_new_tokens=250,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.local_tokenizer.eos_token_id
            )
        
        response = self.local_tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract just the answer part
        if "Answer:" in response:
            response = response.split("Answer:")[-1].strip()
        # Clean up any leading/trailing whitespace and ensure we have content
        response = response.strip()
        if not response:
            response = "Based on the provided context, the answer is covered in the course materials."
        return response
    
    def _generate_fallback(self, query: str, context_docs: List[Dict[str, Any]]) -> str:
        """Generate simple fallback response without LLM."""
        if not context_docs:
            return "I don't have enough information to answer your question. Please provide more context or check if the course materials are properly loaded."
        
        # Use the most relevant context
        best_doc = context_docs[0]
        return f"Based on the course materials: {best_doc['content'][:300]}..." if len(best_doc['content']) > 300 else best_doc['content']
    
    def summarize_course(self, course_content: str, focus_topics: Optional[List[str]] = None) -> str:
        """Generate a summary of course content."""
        if focus_topics:
            topic_filter = f"Focus on these topics: {', '.join(focus_topics)}"
        else:
            topic_filter = ""
        
        prompt = f"""Summarize the following course content.

{topic_filter}

Content:
{course_content[:2000]}...

Provide:
1. Main topics covered
2. Key concepts explained
3. Important takeaways

Summary:"""
        
        if self.local_model and self.local_tokenizer:
            return self._generate_local(prompt)
        elif self.client:
            return self._generate_openai(prompt)
        else:
            # Simple extractive summary
            from text_processor import TextProcessor
            processor = TextProcessor()
            return processor.summarize_text(course_content[:2000], 5)
    
    def generate_quiz(self, topics: List[str], num_questions: int = 5) -> List[Dict[str, Any]]:
        """Generate quiz questions based on topics."""
        questions = []
        
        for topic in topics[:num_questions]:
            prompt = f"""Generate a multiple choice question about: {topic}

Question format:
- Question: [clear question]
- Options: A) ..., B) ..., C) ..., D) ...
- Correct: [correct letter]
- Explanation: [brief explanation]

Question:"""
            
            if self.client:
                response = self._generate_openai(prompt)
                questions.append(self._parse_quiz_response(response))
            else:
                questions.append({
                    "question": f"What is the main concept of {topic}?",
                    "options": ["A) Definition", "B) Application", "C) History", "D) Example"],
                    "correct": "A",
                    "explanation": f"This covers the fundamental aspects of {topic}"
                })
        
        return questions
    
    def _parse_quiz_response(self, response: str) -> Dict[str, Any]:
        """Parse LLM quiz response into structured format."""
        result = {}
        lines = response.strip().split('\n')
        
        for line in lines:
            if line.startswith('Question:'):
                result['question'] = line.split(':', 1)[1].strip()
            elif line.startswith('Correct:'):
                result['correct'] = line.split(':', 1)[1].strip()
            elif line.startswith('Explanation:'):
                result['explanation'] = line.split(':', 1)[1].strip()
        
        return result


def create_assistant() -> LLMAssistant:
    """Factory function to create LLM assistant."""
    return LLMAssistant()