#!/usr/bin/env python
"""Start backend server on port 8000."""

import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')

import uvicorn

if __name__ == "__main__":
    print("Starting backend server on port 8000...")
    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False
    )
