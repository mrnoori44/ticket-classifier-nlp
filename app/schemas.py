from pydantic import BaseModel
from typing import List, Optional


class QueryRequest(BaseModel):
    text: str


class FAQSource(BaseModel):
    rank:   int
    intent: str
    answer: str
    score:  float


class ClassifyResponse(BaseModel):
    intent:     str
    confidence: float


class FAQResponse(BaseModel):
    query:   str
    sources: List[FAQSource]


class QueryResponse(BaseModel):
    query:      str
    intent:     str
    confidence: float
    answer:     str
    sources:    List[FAQSource]