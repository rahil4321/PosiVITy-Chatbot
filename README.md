# PosiVITy - Your Mindful Companion 🧠✨

**Status:** In Development for Code2Create Hackathon

PosiVITy is an AI-powered chatbot designed to provide a confidential and mindful companion for students at VIT, helping them navigate the stresses of campus life and promote daily mental well-being.

---

## Project Structure

This repository contains the full codebase for the PosiVITy application, which is structured as a monorepo with a separate backend and frontend.

/
├── main.py             # FastAPI Backend: AI logic, mood detection, API endpoints
├── requirements.txt    # Python dependencies for the backend
├── .gitignore          # Specifies files to ignore (like .venv, node_modules)
└── vit-buddy-frontend/ # (In Development) React Native frontend application

## Current Progress (12 Hours In)

-   [x] **Backend API:** Core server set up with FastAPI.
-   [x] **AI Logic:** Implemented the transformer-based model for mood detection from text.
-   [x] **Context & Safety:** Added keyword detection for student-specific contexts (exams, etc.) and safety triggers.
-   [ ] **Frontend UI:** Designing the user interface in React Native.
-   [ ] **API Integration:** Connecting the frontend to the backend API.

---

## How to Run the Backend

1.  Create a virtual environment: `python3 -m venv .venv`
2.  Activate it: `source .venv/bin/activate`
3.  Install dependencies: `pip install -r requirements.txt`
4.  Run the server: `uvicorn main:app --reload`