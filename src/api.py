from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from src.schemas import QueryRequest, LLMResponse, Citation
from src.database import retrieve_context
from src.llm_engine import generate_response

app = FastAPI(title="Opti-RAG Edge API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/query", response_model=LLMResponse)
async def process_query(request: QueryRequest):
    try:
        contexts, db_citations = retrieve_context(request.query, top_k=2)
        
        # Deduplication Logic
        seen, unique_c, unique_cit = set(), [], []
        for c, cit in zip(contexts, db_citations):
            if c not in seen:
                unique_c.append(c); unique_cit.append(cit); seen.add(c)
        
        if not unique_c:
            return LLMResponse(answer="No info found.", citations=[], retrieved_chunks=[])

        llm_response = await generate_response(request.query, unique_c, unique_cit)

        # Validation Defense
        valid_pages = {c['page_number'] for c in unique_cit}
        valid_files = {c['filename'] for c in unique_cit}
        validated_citations = [c for c in llm_response.citations if c.page_number in valid_pages and c.filename in valid_files]

        llm_response.citations = validated_citations
        llm_response.retrieved_chunks = unique_c
        return llm_response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))