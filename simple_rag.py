"""
Simple RAG (Retrieval Augmented Generation) Example
====================================================
This demonstrates the core concept of RAG:
1. Store documents/text in a knowledge base
2. Retrieve relevant documents based on a query
3. Pass retrieved documents + query to LLM for answer generation
"""

from typing import List, Dict
import json

# Step 1: Simple Vector Storage (Simulated)
class SimpleRAG:
    """Basic RAG system without external dependencies"""
    
    def __init__(self):
        """Initialize RAG with empty knowledge base"""
        self.documents = []
        self.embeddings = {}  # Simple word-based similarity
    
    def add_document(self, text: str, doc_id: str = None) -> None:
        """Add a document to the knowledge base"""
        if doc_id is None:
            doc_id = f"doc_{len(self.documents)}"
        
        self.documents.append({
            "id": doc_id,
            "text": text,
            "words": set(text.lower().split())
        })
        print(f"✓ Added document: {doc_id}")
    
    def simple_similarity(self, query: str, doc_words: set) -> float:
        """
        Calculate similarity between query and document
        Using simple word overlap (Jaccard similarity)
        """
        query_words = set(query.lower().split())
        
        if not query_words or not doc_words:
            return 0.0
        
        # Intersection / Union
        intersection = len(query_words & doc_words)
        union = len(query_words | doc_words)
        
        return intersection / union if union > 0 else 0.0
    
    def retrieve_documents(self, query: str, top_k: int = 2) -> List[Dict]:
        """
        Retrieve top-k most relevant documents for the query
        This is the "Retrieval" part of RAG
        """
        scores = []
        
        for doc in self.documents:
            similarity = self.simple_similarity(query, doc["words"])
            scores.append({
                "id": doc["id"],
                "text": doc["text"],
                "score": similarity
            })
        
        # Sort by similarity and return top-k
        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]
    
    def augment_prompt(self, query: str, retrieved_docs: List[Dict]) -> str:
        """
        Create an augmented prompt with retrieved context
        This is the "Augmentation" part of RAG
        """
        context = "\n".join([doc["text"] for doc in retrieved_docs])
        
        augmented_prompt = f"""Context from knowledge base:
{context}

Question: {query}

Answer based on the context above:"""
        
        return augmented_prompt
    
    def generate_answer(self, query: str) -> Dict:
        """
        Full RAG pipeline:
        1. Retrieve relevant documents
        2. Augment prompt with context
        3. Return context and augmented prompt
        """
        # Step 1: Retrieve
        retrieved_docs = self.retrieve_documents(query, top_k=2)
        
        # Step 2: Augment
        augmented_prompt = self.augment_prompt(query, retrieved_docs)
        
        return {
            "query": query,
            "retrieved_documents": retrieved_docs,
            "augmented_prompt": augmented_prompt,
            "note": "In production, this augmented_prompt would be sent to an LLM like GPT-4"
        }


# Example Usage
if __name__ == "__main__":
    print("=" * 60)
    print("SIMPLE RAG SYSTEM DEMONSTRATION")
    print("=" * 60)
    
    # Initialize RAG system
    rag = SimpleRAG()
    
    # Step 1: Add documents to knowledge base
    print("\n[STEP 1] Adding documents to knowledge base...")
    print("-" * 60)
    
    rag.add_document(
        "Python is a high-level programming language known for its simplicity and readability. "
        "It's widely used in data science, web development, and automation.",
        "python_intro"
    )
    
    rag.add_document(
        "Machine Learning is a subset of Artificial Intelligence that enables systems to learn "
        "and improve from experience without being explicitly programmed.",
        "ml_intro"
    )
    
    rag.add_document(
        "Data Science combines statistics, programming, and domain knowledge to extract "
        "insights from data. Python is the most popular language for data science.",
        "data_science_intro"
    )
    
    rag.add_document(
        "Deep Learning uses neural networks with multiple layers to process data. "
        "It powers modern AI applications like ChatGPT and image recognition.",
        "deep_learning_intro"
    )
    
    # Step 2: Query the system
    print("\n[STEP 2] Querying the RAG system...")
    print("-" * 60)
    
    query = "What is Python used for?"
    print(f"\nQuery: '{query}'")
    
    result = rag.generate_answer(query)
    
    # Display results
    print("\n[RETRIEVAL RESULTS]")
    print("Retrieved relevant documents:")
    for i, doc in enumerate(result["retrieved_documents"], 1):
        print(f"\n  Document {i} (ID: {doc['id']}, Score: {doc['score']:.2f}):")
        print(f"  {doc['text'][:100]}...")
    
    print("\n[AUGMENTED PROMPT]")
    print(result["augmented_prompt"])
    
    print("\n[INFO]")
    print(result["note"])
    
    # Step 3: Another example query
    print("\n" + "=" * 60)
    print("SECOND QUERY EXAMPLE")
    print("=" * 60)
    
    query2 = "machine learning and neural networks"
    print(f"\nQuery: '{query2}'")
    
    result2 = rag.generate_answer(query2)
    
    print("\n[RETRIEVAL RESULTS]")
    for i, doc in enumerate(result2["retrieved_documents"], 1):
        print(f"\n  Document {i} (ID: {doc['id']}, Score: {doc['score']:.2f}):")
        print(f"  {doc['text'][:100]}...")
    
    print("\n[AUGMENTED PROMPT]")
    print(result2["augmented_prompt"])
