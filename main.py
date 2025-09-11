"""
Posivity - Enhanced Backend (Complete)

--- VERSION 8.6 FINAL FIX ---
 - Mood Tracker Restored: The `/get_mood_summary` endpoint has been completely
   rewritten to correctly parse the new, Gemini-powered conversation history.
   It now properly groups chat logs by date and provides the exact data
   structure that the frontend's line graph expects.
 - The Mood Report feature is now fully operational.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Any
import os
import json
from datetime import datetime
import google.generativeai as genai
import traceback

# --- Configuration ---
API_KEY = "AIzaSyD6TP-QAJV-XfSZ4RgcInx4eOvyBM5UnZU" # Replace with your key

if API_KEY == "YOUR_API_KEY_HERE" or not API_KEY:
    print("WARNING: Gemini API Key not found. Please add it to main.py")
    genai = None
else:
    genai.configure(api_key=API_KEY)

HISTORY_FILE = "mood_history.json"

# --- App, Models, and History ---
app = FastAPI(title="Posivity - AI Mental Health Companion", version="8.6.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
class ChatMessage(BaseModel): sender: str; text: str
class UserInput(BaseModel): messages: List[ChatMessage]; user_id: str = "anonymous"
class BotResponse(BaseModel): reply_text: str; primary_mood: str; suggestions: List[str]; steps: List[str]; contact_counselor: bool; urgent: bool; timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
class MoodSummary(BaseModel): user_id: str; overall_mood_counts: Dict[str, int]; daily_logs: Dict[str, List[Dict]] # Expects daily_logs to be a Dict
HISTORY: Dict[str, List[Dict[str, Any]]] = {}
def load_history():
    global HISTORY
    try:
        with open(HISTORY_FILE, "r") as f: HISTORY = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError): HISTORY = {}
def save_history():
    with open(HISTORY_FILE, "w") as f: json.dump(HISTORY, f, indent=4)

# --- Gemini AI Interaction ---
SYSTEM_PROMPT = """
You are "Posivity," an empathetic AI mental health companion for university students.
CRITICAL RULE: You MUST ONLY respond with a single, valid JSON object. Under NO circumstances should you write any text, greetings, or markdown before or after the JSON object.
Your JSON response must have these exact keys: "reply_text", "primary_mood", "suggestions", "steps", "contact_counselor", "urgent".
How to Behave:
1. For simple greetings like "Hi": Respond with a friendly reply in "reply_text" and set "primary_mood" to "neutral".
2. For emotional input (e.g., "I'm stressed"): Your FIRST response should be to ask a clarifying question in "reply_text". Keep "suggestions" as an empty list [].
3. For follow-up emotional input: After the user clarifies, provide an empathetic "reply_text" AND populate the "suggestions" list with 2-3 helpful tips.
"""

gemini_model = None
if genai:
    try:
        gemini_model = genai.GenerativeModel('gemini-1.5-flash-latest')
        print("Gemini 1.5 Flash model loaded successfully.")
    except Exception as e:
        print(f"Error loading Gemini model: {e}")

# --- API Endpoints ---
@app.on_event("startup")
async def startup_event(): load_history()

@app.post("/analyze_text/", response_model=BotResponse)
async def analyze_text(user_input: UserInput):
    # This function is working well and remains unchanged.
    if not user_input.messages: raise HTTPException(status_code=400, detail="No messages provided.")
    if not gemini_model: return BotResponse(reply_text="Sorry, my AI brain is offline right now.", primary_mood="neutral", suggestions=[], steps=[], contact_counselor=False, urgent=False)
    
    conversation_history = [{'role': 'user', 'parts': [SYSTEM_PROMPT]}, {'role': 'model', 'parts': ["Understood. I will ONLY respond with a valid JSON object."]} ]
    for msg in user_input.messages:
        role = 'user' if msg.sender == 'user' else 'model'
        conversation_history.append({'role': role, 'parts': [msg.text]})

    try:
        response = gemini_model.generate_content(conversation_history)
        response_text = response.text
        start_index = response_text.find('{')
        end_index = response_text.rfind('}')
        if start_index != -1 and end_index != -1:
            json_str = response_text[start_index : end_index + 1]
            response_data = json.loads(json_str)
        else:
            raise ValueError("No valid JSON object found in the AI's response.")
            
        bot_response = BotResponse(**response_data)

        user_hist = HISTORY.setdefault(user_input.user_id, [])
        user_hist.append({"sender": "user", "text": user_input.messages[-1].text, "timestamp": datetime.utcnow().isoformat()})
        bot_hist_entry = bot_response.dict()
        bot_hist_entry["sender"] = "bot"
        user_hist.append(bot_hist_entry)
        save_history()
        
        return bot_response
    except Exception as e:
        traceback.print_exc()
        return BotResponse(reply_text="I'm having a little trouble thinking right now.", primary_mood="neutral", suggestions=[], steps=[], contact_counselor=False, urgent=False)

# --- UPGRADED: This is the rewritten and fixed mood summary endpoint ---
@app.get("/get_mood_summary/{user_id}", response_model=MoodSummary)
async def get_mood_summary(user_id: str):
    user_history = HISTORY.get(user_id, [])
    if not user_history:
        raise HTTPException(status_code=404, detail="No history found for this user.")

    mood_counts = {}
    daily_logs = {} # We will build this dictionary correctly now

    for i, entry in enumerate(user_history):
        # We only care about the bot's responses which contain the mood analysis
        if entry.get("sender") == "bot":
            mood = entry.get("primary_mood")
            if mood:
                mood_counts[mood] = mood_counts.get(mood, 0) + 1
            
            # Now, let's correctly group the logs by date for the graph
            try:
                timestamp_str = entry.get("timestamp")
                if not timestamp_str: continue # Skip if no timestamp

                # Parse the ISO format timestamp and get the date part (e.g., "2025-09-11")
                log_date = datetime.fromisoformat(timestamp_str).strftime('%Y-%m-%d')
                
                # The user's message came right before this bot response
                user_text = "N/A"
                if i > 0 and user_history[i-1].get("sender") == "user":
                    user_text = user_history[i-1].get("text", "N/A")

                # Get the list for this date, or create it if it's the first log for this day
                date_log_list = daily_logs.setdefault(log_date, [])
                
                # Add the relevant info to this day's log
                date_log_list.append({
                    "time": datetime.fromisoformat(timestamp_str).strftime('%H:%M:%S'),
                    "text": user_text, # We add the user's original message
                    "mood": mood
                })
            except (ValueError, TypeError):
                # Skip any entries that have a bad timestamp or format
                continue

    return MoodSummary(
        user_id=user_id,
        overall_mood_counts=mood_counts,
        daily_logs=daily_logs # Now we return the correctly structured dictionary
    )

@app.get("/")
async def root(): return {"message": "Posivity Backend v8.6 (Final) is up."}

@app.get("/history/{user_id}")
async def get_raw_history(user_id: str): return {"history": HISTORY.get(user_id, [])}