from fastapi import FastAPI
from pydantic import BaseModel
from matcher import find_similar_problems

app = FastAPI()

class Query(BaseModel):
    problem_text: str

@app.post("/match")
def match_problem(query: Query):
    results = find_similar_problems(query.problem_text)
    return {"matches": results}