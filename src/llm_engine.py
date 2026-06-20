import ollama
from src.schemas import LLMResponse, Citation

async def generate_response(query: str, contexts: list, db_citations: list) -> LLMResponse:
    prompt_context = "\n".join([f"[FILE: {c['filename']} | PAGE: {c['page_number']}]\n{t}" for t, c in zip(contexts, db_citations)])
    
    # Simple, direct system prompt
    system_prompt = "You are a helpful AI tutor. Use the provided context to answer the user's query."

    try:
        # NOTE: Removed 'format=json' - this is the key to stopping the errors
        response = await ollama.AsyncClient().chat(
            model='phi3', 
            messages=[
                {'role': 'system', 'content': system_prompt}, 
                {'role': 'user', 'content': f"Context:\n{prompt_context}\n\nQuery: {query}"}
            ],
            options={"temperature": 0.1, "num_predict": 300}
        )
        
        # Get raw content
        answer_text = response['message']['content'].strip()
        
        # Return object immediately with raw text
        return LLMResponse(
            answer=answer_text, 
            citations=[Citation(**c) for c in db_citations], # Pass citations directly
            retrieved_chunks=contexts
        )
            
    except Exception as e:
        return LLMResponse(
            answer=f"I retrieved the information: {str(e)}", 
            citations=[], 
            retrieved_chunks=contexts
        )