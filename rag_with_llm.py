"""
RAG with Local LLM Integration (Ollama)
========================================
This example shows RAG with local LLM integration using Ollama API
Ollama runs at http://localhost:11434/
"""

import os
import requests
from typing import List, Dict
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class RAGWithLLM:
    """RAG system with local LLM integration"""
    
    def __init__(self):
        """Initialize with local LLM (Ollama)"""
        self.llm_url = os.getenv("LLM_URL", "http://localhost:11434/api/generate")
        self.model = os.getenv("LLM_MODEL", "llama3:latest")
        self.documents = []
        
        # Check if LLM is available
        self.use_llm = self._check_llm_available()
        if not self.use_llm:
            print("⚠ Local LLM not available. Make sure Ollama is running at http://localhost:11434/")
    
    def _check_llm_available(self) -> bool:
        """Check if local LLM is running"""
        try:
            response = requests.get(
                "http://localhost:11434/api/tags",
                timeout=2
            )
            return response.status_code == 200
        except:
            return False
    
    def add_document(self, text: str, doc_id: str = None) -> None:
        """Add document to knowledge base"""
        if doc_id is None:
            doc_id = f"doc_{len(self.documents)}"
        
        self.documents.append({
            "id": doc_id,
            "text": text,
            "words": set(text.lower().split())
        })
    
    def retrieve_documents(self, query: str, top_k: int = 2) -> List[Dict]:
        """Retrieve relevant documents based on query"""
        scores = []
        query_words = set(query.lower().split())
        
        for doc in self.documents:
            doc_words = doc["words"]
            intersection = len(query_words & doc_words)
            union = len(query_words | doc_words)
            similarity = intersection / union if union > 0 else 0.0
            
            scores.append({
                "id": doc["id"],
                "text": doc["text"],
                "score": similarity
            })
        
        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]
    
    def generate_answer_with_llm(self, query: str) -> str:
        """Generate answer using local LLM with retrieved context"""
        # Retrieve relevant documents
        retrieved_docs = self.retrieve_documents(query, top_k=2)
        context = "\n".join([doc["text"] for doc in retrieved_docs])
        
        # Create prompt
        prompt = f"""Context:
{context}

Question: {query}

Answer:"""
        
        if self.use_llm:
            try:
                response = requests.post(
                    self.llm_url,
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "temperature": 0.7
                    },
                    timeout=30
                )
                
                if response.status_code == 200:
                    return response.json().get("response", "No response from LLM")
                else:
                    print(f"LLM Error: {response.status_code}")
                    return self._mock_response(query)
            except Exception as e:
                print(f"Error calling local LLM: {e}")
                return self._mock_response(query)
        else:
            return self._mock_response(query)
    
    def _mock_response(self, query: str) -> str:
        """Return mock response when OpenAI is not available"""
        return f"[Mock Response] Based on the context, here's an answer to '{query}'"


if __name__ == "__main__":
    print("RAG System with LLM Integration")
    print("=" * 60)
    
    rag = RAGWithLLM()
    
    # Add documents
    rag.add_document(
        "Python is a versatile language used in web development, data science, "
        "machine learning, and scientific computing."
    )
    rag.add_document(
        "FastAPI is a modern Python web framework for building APIs with automatic "
        "documentation and high performance."
    )
    
    # Query
    query = "What is Python used for?"
    answer = rag.generate_answer_with_llm(query)
    
    print(f"\nQuery: {query}")
    print(f"Answer: {answer}")
