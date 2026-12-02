"""api/main.py — FastAPI application entry point."""

from fastapi import FastAPI

app = FastAPI(title="AR Scout", version="0.1.0")

from api.routes import register_routes
register_routes(app)
