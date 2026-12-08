from fastapi import FastAPI
import ollama
import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)

app = FastAPI() # Create the FastAPI application

# Connect to the same ChromaDB collection you built in Step 2
client = chromadb.PersistentClient(path="./chroma_db")

ef = OllamaEmbeddingFunction(
    model_name="nomic-embed-text", 
    url="http://localhost:11434",
)

collection = client.get_or_create_collection(
    name="personal_profile",
    embedding_function=ef,
)

@app.get("/ask") # This creates a GET endpoint at /ask
def ask(question: str): # FastAPI automatically reads the "question" from URL query string
    # Step 1: RETRIEVE - search ChromaDB for the 2 most relevant chunks 
    results = collection.query(
        query_texts=[question], # DB converts this to a vector and find similar chunks
        n_results=2, # Returns the top 2 matches
    )

    # Get the distance score of the closest match 
    # ChromaDB returns a List of lists for distances
    best_distance = results["distances"][0][0] if results["distances"] else 2.0

    # If the match is too weak (distance is too high), block the answer
    if best_distance > 1.2:
        return {
            "question" : question, 
            "answer": "I am sorry, but that information is not in profile.txt.",
            "content_used": [], 
            "distance": best_distance
        }

    # Combine the matching chunks into a single string
    context = "\n\n".join(results["documents"][0])

    # Step 2: AUGMENT - build a prompt that includes the retrieved context
    augmented_prompt = f"""Use the following context to answer the question.
        If the context doesn't contain relevant information, say so.
    
        Context:
        {context}
    
        Question: {question}"""

    # Step 3: GENERATE - send the augmented prompt to the local LLM
    response = ollama.chat(
        model="qwen2.5:0.5b", 
        messages=[{"role" : "user", "content": augmented_prompt}],
    )

    # Return the answer along with the context so users can verify the source
    return {
        "question": question, 
        "answer": response["message"]["content"], 
        "context_used": results["documents"][0], 
        "distance": best_distance
    }