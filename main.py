"""
VIT Buddy - Enhanced Backend (Complete)

Features:
 - FastAPI server
 - Emotion detection using a transformer model (top_k)
 - Context detection via keywords
 - Structured multi-step suggestions (context + emotion aware)
 - Safety checks (self-harm / crisis detection)
 - History storage (in-memory, simple)
 - Clear debug logging and graceful fallbacks

--- VERSION 3.0 ENHANCEMENTS ---
 - Rule-Based Emotion Overrides: A new system to detect powerful, emotionally-charged
   words (e.g., "betrayed", "heartbroken") and override the AI's neutral guess,
   ensuring an empathetic response in critical situations.
 - Nuanced Emotion Analysis: Considers the top 2 emotions for more accurate responses.
 - Improved Mood Mapping: More logical mapping of raw emotions like 'disgust' and 'surprise'.
 - Expanded Suggestion Templates & Vocabulary for better relevance.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Optional, Any
import random
import traceback

# --- Constants for easier tuning ---
COUNSELOR_CONFIDENCE_THRESHOLD = 0.75
SECONDARY_EMOTION_THRESHOLD = 0.20

# Attempt to import transformers; if not installed, server will still run but model unavailable
try:
    from transformers import pipeline
    MODEL_AVAILABLE = True
except Exception:
    pipeline = None
    MODEL_AVAILABLE = False

# -------------------------
# App & CORS
# -------------------------
app = FastAPI(title="VIT Buddy - AI Mental Health Companion",
              description="Emotion-aware companion that gives multi-step, contextual suggestions.",
              version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

# -------------------------
# Models / DTOs
# -------------------------
class UserInput(BaseModel):
    text: str
    user_id: Optional[str] = "anonymous"

class AnalysisResponse(BaseModel):
    detected_emotions: Dict[str, float]
    primary_mood: str
    mood_confidence: float
    contexts: List[str]
    suggestions: List[str]
    steps: List[str]
    contact_counselor: bool
    urgent: bool

# -------------------------
# In-memory history store (simple)
# -------------------------
HISTORY: Dict[str, List[Dict[str, Any]]] = {}

# -------------------------
# Load emotion classifier (best-effort)
# -------------------------
emotion_classifier = None
if MODEL_AVAILABLE:
    try:
        print("Loading emotion classifier model ('j-hartmann/emotion-english-distilroberta-base') ...")
        emotion_classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=5,
            return_all_scores=False
        )
        print("Model loaded.")
    except Exception as e:
        print(f"Warning: Failed to load transformer model: {e}")
        emotion_classifier = None
else:
    print("Transformers not available; emotion model disabled.")

# -------------------------
# Keyword Contexts & Triggers
# -------------------------
CONTEXT_KEYWORDS = {
    "exam": ["exam", "exams", "study", "studying", "marks", "grade", "result", "test", "syllabus", "paper", "cat", "fat"],
    "relationship": ["relationship", "girlfriend", "boyfriend", "breakup", "friend", "friends", "crush", "love", "betrayed", "cheated", "dumped", "heartbroken"],
    "loneliness": ["lonely", "alone", "isolated", "nobody", "no one", "left out"],
    "sleep": ["sleep", "insomnia", "night", "sleepless", "can't sleep"],
    "health": ["health", "ill", "sick", "fever", "pain", "doctor"],
    "work": ["work", "internship", "job", "project", "deadline", "placement"],
    "finance": ["money", "fees", "expensive", "broke", "loan"],
}

# --- NEW: Rule-based overrides for specific high-impact words ---
EMOTIONAL_TRIGGERS = {
    "sadness": ["betrayed", "dumped", "grieving", "heartbroken", "left me", "abandoned"],
    "anger": ["cheated", "lied to me", "backstabbed", "used me"],
}


# -------------------------
# Suggestion templates by simplified mood and context
# -------------------------
SUGGESTION_TEMPLATES = {
    "happy": {
        "default": [
            "That's wonderful to hear! It's great to embrace these moments. Try to share this feeling with someone.",
            "Awesome! Let's hold on to this positive energy. Consider writing down what made you happy to revisit later."
        ]
    },
    "sad": {
        "default": [
            "I'm so sorry you're feeling this way. Please be kind to yourself. A small, gentle action like listening to a comforting song can help.",
            "Sadness can feel heavy. A simple grounding technique: name 5 things you can see, 4 you can touch, 3 you can hear."
        ],
        "exam": [
            "It's completely understandable to feel sad about exams. Take a 15-minute break to do something you enjoy before returning.",
            "Don't let one result define you. Focus on one small, manageable topic to regain a sense of control."
        ],
        "relationship": [
            "Relationship troubles, especially betrayal, are incredibly painful. Please allow yourself the space to feel this without judgment.",
            "It might help to write down your thoughts in a journal or a letter you don't have to send. It can clarify your feelings."
        ]
    },
    "angry": {
        "default": [
            "That sounds really frustrating. It's okay to feel angry. A quick physical release like a brisk walk can help process it.",
            "When you're feeling angry, your breathing gets shallow. Try to take 5 deep, slow breaths to calm your nervous system."
        ],
        "exam": [
            "Feeling angry about an exam or a grade is valid. It shows you care. Channel that energy into a constructive plan for what you can control.",
            "Step away from the books for a bit. When you're angry, you can't think clearly. Come back when you feel a bit calmer."
        ],
         "relationship": [
            "Feeling angry after being let down is a completely normal and valid response. Your feelings matter.",
            "Channel that anger into something physical, like a brisk walk or exercise, to release the immediate tension."
        ]
    },
    "anxious": {
        "default": [
            "Anxiety can feel overwhelming. Let's try a simple breathing exercise: Inhale for 4 seconds, hold for 4, and exhale slowly for 6.",
            "When thoughts are spiraling, try to bring your focus to the present moment. What is one thing in front of you that you can describe in detail?"
        ],
        "sleep": [
            "Anxiety at night is very common. Try a 'brain dump' - write down everything on your mind 30 minutes before bed to get it out of your head.",
            "Avoid screens and opt for a calming, non-caffeinated drink. A gentle routine signals to your body that it's time to rest."
        ],
        "exam": [
            "Test anxiety is real. Remember, your grade doesn't define your worth. Focus on the process, not just the outcome."
        ]
    },
    "stressed": {
        "default": [
            "Stress can feel like you're juggling too much. Let's simplify. What is the ONE most important thing to do in the next hour?",
            "Remember to take micro-breaks. Stand up, stretch, get some water. Just 60 seconds can make a difference."
        ],
        "work": [
            "Work and project deadlines are a major source of stress. Break the biggest task into tiny, manageable sub-tasks."
        ]
    },
    "neutral": {
        "default": [
            "Thanks for sharing. Is there anything specific on your mind, or would you like to try a simple mood-boosting exercise?",
            "Sometimes just being is enough. If you'd like, I can suggest a short, calming audio track or a breathing exercise."
        ],
        "surprise": [
            "It sounds like something unexpected happened. That can bring up a lot of different feelings.",
            "Take a moment to process this surprise. How are you feeling about it right now?"
        ]
    },
    "fallback": {
        "default": [
            "Thank you for sharing that with me. It's not always easy. Could you tell me a bit more about what's on your mind?",
            "I'm here to listen. If you'd like, I can offer some simple exercises that might help."
        ]
    }
}

# -------------------------
# Self-harm / crisis keyword detection (urgent)
# -------------------------
CRISIS_KEYWORDS = [
    "suicide", "kill myself", "end my life", "want to die", "hurt myself", "die by suicide",
    "i can't go on", "i want to die", "i will kill myself"
]

# -------------------------
# Helpers
# -------------------------
def normalize_text(text: str) -> str:
    return text.lower().strip()

def detect_contexts(text: str) -> List[str]:
    txt = normalize_text(text)
    found = []
    for ctx, keywords in CONTEXT_KEYWORDS.items():
        if any(kw in txt for kw in keywords):
            found.append(ctx)
    return found

def contains_crisis_terms(text: str) -> bool:
    txt = normalize_text(text)
    return any(kw in txt for kw in CRISIS_KEYWORDS)

# --- NEW: Helper function to apply rule-based overrides ---
def apply_emotion_overrides(text: str, emotions: Dict[str, float]) -> Dict[str, float]:
    """Checks for powerful trigger words and boosts their corresponding emotion score."""
    txt = normalize_text(text)
    for mood, triggers in EMOTIONAL_TRIGGERS.items():
        if any(trigger in txt for trigger in triggers):
            # If a trigger is found, heavily boost its score to ensure it becomes primary
            emotions[mood] = emotions.get(mood, 0) + 1.0 # Add 1.0 to dominate other scores
            print(f"OVERRIDE APPLIED: Found trigger for '{mood}'.")
    return emotions

# -------------------------
# Map raw model labels to simplified mood categories
# -------------------------
LABEL_MAP = {
    "joy": "happy",
    "love": "happy",
    "sadness": "sad",
    "anger": "angry",
    "disgust": "angry",
    "fear": "anxious",
    "surprise": "neutral",
    "neutral": "neutral"
}

# -------------------------
# Suggestion generator (ENHANCED LOGIC)
# -------------------------
def generate_suggestions(detected_emotions: Dict[str, float], contexts: List[str], text: str) -> Dict[str, Any]:
    primary_mood = "neutral"
    primary_conf = 0.0
    secondary_mood_text = ""

    if detected_emotions:
        sorted_emotions = sorted(detected_emotions.items(), key=lambda item: item[1], reverse=True)
        primary_raw, primary_conf = sorted_emotions[0]
        primary_mood = LABEL_MAP.get(primary_raw, "neutral")

        if len(sorted_emotions) > 1:
            secondary_raw, secondary_conf = sorted_emotions[1]
            if secondary_conf > SECONDARY_EMOTION_THRESHOLD:
                secondary_mood = LABEL_MAP.get(secondary_raw, "")
                if secondary_mood and secondary_mood != primary_mood:
                    secondary_mood_text = f" and perhaps a bit {secondary_mood}"
    else:
        primary_raw = "neutral"

    urgent = contains_crisis_terms(text)
    contact_counselor = urgent

    if primary_mood in {"sad", "anxious", "stressed", "angry"} and primary_conf > COUNSELOR_CONFIDENCE_THRESHOLD:
        contact_counselor = True

    suggestions = []
    steps = []

    mood_templates = SUGGESTION_TEMPLATES.get(primary_mood, SUGGESTION_TEMPLATES["fallback"])
    suggestions.extend(mood_templates.get("default", []))
    
    if primary_raw == "surprise" and "surprise" in mood_templates:
        suggestions = mood_templates["surprise"] + suggestions

    for ctx in contexts:
        if ctx_tmpls := mood_templates.get(ctx):
            suggestions = ctx_tmpls + suggestions

    empathy_openers = [
        f"It sounds like you're feeling {primary_mood}{secondary_mood_text}. Thank you for sharing that with me.",
        f"Feeling {primary_mood} is completely understandable{secondary_mood_text}. Let's walk through this.",
        f"I hear you. It takes courage to talk about feeling {primary_mood}{secondary_mood_text}."
    ]
    steps.append(random.choice(empathy_openers))

    if primary_mood == "anxious":
        steps.append("Step 1: Let's try to calm your body first. Try the 4-4-6 breathing technique: inhale for 4s, hold for 4s, and exhale slowly for 6s.")
    elif primary_mood == "sad":
        steps.append("Step 1: Please be gentle with yourself. Take a moment to stand up, stretch, or look out a window.")
    elif primary_mood == "angry":
        steps.append("Step 1: Let's get this energy out. Step away for a moment and do a quick physical release, like shaking your hands or a brisk walk.")
    elif primary_mood == "stressed":
        steps.append("Step 1: Let's simplify. Write down the top 3 things on your mind. We don't have to solve them, just name them.")
    elif primary_mood == "happy":
        steps.append("Step 1: That's fantastic! Let's savor this feeling. Take a moment to notice what feels good in your body right now.")
    else:
        steps.append("Step 1: Let's check in with your body. Try a quick scan from head to toe and notice any tension without judgment.")

    steps.append("Step 2: When you're ready, think about one small thing you have control over in this situation.")

    if "exam" in contexts:
        steps.append("For studying: Try the Pomodoro technique. Work for 25 minutes, then take a real 5-minute break away from your desk.")
    if "sleep" in contexts:
        steps.append("For sleep: A relaxing pre-sleep routine is key. Try to dim the lights and avoid screens for 30 minutes before bed.")

    if urgent:
        emergency_lines = [
            "It sounds like you are in crisis. Your safety is the most important thing right now.",
            "Please reach out for immediate help. You can contact a crisis hotline or emergency services in your area."
        ]
        suggestions = emergency_lines
        steps = ["URGENT: If you are in immediate danger, please call emergency services or a crisis helpline now."]

    return {
        "primary_mood": primary_mood,
        "mood_confidence": float(primary_conf),
        "suggestions": suggestions[:4],
        "steps": steps[:5],
        "contact_counselor": contact_counselor,
        "urgent": urgent
    }

# -------------------------
# Utility: parse model output
# -------------------------
def parse_model_output(raw_output: Any) -> Dict[str, float]:
    try:
        if not raw_output: return {}
        if isinstance(raw_output, list) and raw_output:
            items = raw_output[0] if isinstance(raw_output[0], list) else raw_output
            return {str(item.get("label", "")).lower(): float(item.get("score", 0.0)) for item in items if "label" in item and "score" in item}
        return {}
    except Exception:
        return {}

# -------------------------
# Main analyze endpoint
# -------------------------
@app.post("/analyze_text/", response_model=AnalysisResponse)
async def analyze_text(user_input: UserInput):
    print("\n--- NEW REQUEST ---")
    print(f"User: {user_input.user_id}  Text: {user_input.text[:200]}")

    txt = (user_input.text or "").strip()
    if not txt:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    try:
        contexts = detect_contexts(txt)
        print("Detected contexts:", contexts)

        detected_emotions = {}
        if emotion_classifier:
            try:
                raw = emotion_classifier(txt)
                scores = parse_model_output(raw)
                if scores:
                    detected_emotions = scores
                print("Raw model scores:", detected_emotions)
                
                # --- APPLY THE OVERRIDE LOGIC HERE ---
                detected_emotions = apply_emotion_overrides(txt, detected_emotions)

            except Exception as e:
                print(f"Model inference error: {e}")
                traceback.print_exc()
        else:
            lc = normalize_text(txt)
            if any(w in lc for w in ["happy", "glad", "awesome", "great", "good"]): detected_emotions = {"joy": 0.9}
            elif any(w in lc for w in ["sad", "depressed", "unhappy", "down"]): detected_emotions = {"sadness": 0.9}
            elif any(w in lc for w in ["angry", "mad", "furious"]): detected_emotions = {"anger": 0.9}
            elif any(w in lc for w in ["anxious", "nervous", "worried"]): detected_emotions = {"fear": 0.9}
            else: detected_emotions = {"neutral": 0.6}
            print("Using fallback heuristics for emotion:", detected_emotions)
            detected_emotions = apply_emotion_overrides(txt, detected_emotions)


        gen = generate_suggestions(detected_emotions, contexts, txt)

        user_hist = HISTORY.setdefault(user_input.user_id or "anonymous", [])
        entry = {"text": txt, "response": gen}
        user_hist.append(entry)
        if len(user_hist) > 200: user_hist.pop(0)

        response = AnalysisResponse(
            detected_emotions=detected_emotions,
            contexts=contexts,
            **gen
        )
        print("Response prepared:", response.dict())
        return response

    except HTTPException:
        raise
    except Exception as e:
        print(f"Unexpected error during analysis: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Internal error while analyzing text.")

# -------------------------
# History and Health Endpoints
# -------------------------
@app.get("/history/{user_id}")
async def get_history(user_id: str):
    return {"history": HISTORY.get(user_id, [])}

@app.post("/reset_history/{user_id}")
async def reset_history(user_id: str):
    if user_id in HISTORY:
        HISTORY[user_id] = []
    return {"status": "ok", "message": f"History for {user_id} cleared."}

@app.get("/")
async def root():
    return {"message": "VIT Buddy Backend v3 is up. Try POST /analyze_text/"}

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": bool(emotion_classifier)}