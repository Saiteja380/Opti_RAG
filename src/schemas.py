from pydantic import BaseModel, Field
from typing import List

class Citation(BaseModel):
    filename: str = Field(description="The exact name of the source PDF.")
    page_number: int = Field(description="The exact 1-indexed page number where the fact was found.")

class LLMResponse(BaseModel):
    answer: str = Field(description="The synthesized answer to the user's query.")
    citations: List[Citation] = Field(description="List of specific citations supporting the answer.")
    retrieved_chunks: List[str] = Field(default=[], description="Raw text chunks retrieved from ChromaDB.")

class QueryRequest(BaseModel):
    query: str