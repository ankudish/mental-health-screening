"""Demo of a clinic information system (МИС): the doctor types an anamnesis, the screening score updates live.

The page plays the role of an external system. Its small backend calls the model's public REST API
(POST /predict) the way a real МИС adapter would, so the API key stays on the server and never reaches the
browser. Nothing is stored: consent_to_store is always false and no patient id is sent.

Run:  docker compose --profile demo up -d mis-demo   ->  http://localhost:8050"""
from __future__ import annotations

import os
from pathlib import Path

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

PAGE = Path(__file__).with_name("index.html")
TIMEOUT_SEC = 5

app = FastAPI(title="MIS demo", docs_url=None, redoc_url=None, openapi_url=None)


class ScoreRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=20_000)


@app.get("/")
def page():
    return FileResponse(PAGE, headers={"Cache-Control": "no-store"})


@app.post("/api/score")
def score(req: ScoreRequest):
    url = os.getenv("SCORING_API_URL", "http://localhost:8000") + "/predict"
    try:
        resp = requests.post(url, json={"text": req.text, "consent_to_store": False},
                             headers={"X-API-Key": os.getenv("API_KEY", "")}, timeout=TIMEOUT_SEC)
    except requests.RequestException as exc:
        raise HTTPException(502, "scoring service is not reachable") from exc
    if resp.status_code == 422:  # e.g. no informative tokens
        raise HTTPException(422, "text cannot be scored")
    if resp.status_code != 200:
        raise HTTPException(502, f"scoring service answered {resp.status_code}")
    return resp.json()
