#!/bin/bash
# Start backend
uvicorn backend.main:app --reload --port 8000 &
# Start frontend
cd frontend && npm run dev &
wait
