import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Literal, Optional
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests

app = FastAPI(title="SkinSense AI Backend")
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "168000080775-2aohtfi9hrk6v0naq27uj94rrnhpbpcb.apps.googleusercontent.com")

# Enable CORS for local testing if needed, though we will serve pages from this same port
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Knowledge Base
KB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skincare_kb.json")
with open(KB_PATH, "r") as f:
    KB = json.load(f)

INGREDIENTS = KB["ingredients"]
EXPLICIT_PAIRS = KB["explicit_pairs"]

def find_ingredient(name: str):
    """Finds canonical name and ingredient data matching name or alias (case-insensitive)."""
    name_lower = name.strip().lower()
    for canonical_name, data in INGREDIENTS.items():
        if canonical_name.lower() == name_lower:
            return canonical_name, data
        for alias in data.get("aliases", []):
            if alias.lower() == name_lower:
                return canonical_name, data
    return None, None

@app.get("/api/ingredients")
def get_ingredients():
    """Returns a list of all ingredients with their canonical names and fields."""
    result = []
    for canonical_name, data in INGREDIENTS.items():
        item = {"name": canonical_name}
        item.update(data)
        result.append(item)
    return result

@app.get("/api/ingredients/{name}")
def get_ingredient(name: str):
    """Returns the full record for an ingredient with derived best_with, avoid_mixing, and related_ingredients."""
    canonical_name, data = find_ingredient(name)
    if not canonical_name:
        raise HTTPException(status_code=404, detail=f"Ingredient '{name}' not found")

    best_with = []
    avoid_mixing = []

    # Compute best_with and avoid_mixing from explicit_pairs
    for pair_entry in EXPLICIT_PAIRS:
        pair = pair_entry["pair"]
        if canonical_name in pair:
            # Find the other ingredient in the pair
            other_name = pair[0] if pair[1] == canonical_name else pair[1]
            relationship = pair_entry["relationship"]
            note = pair_entry["note"]

            if relationship == "safe_together":
                best_with.append({"name": other_name, "note": note, "relationship": relationship})
            else:
                avoid_mixing.append({"name": other_name, "note": note, "relationship": relationship})

    # Compute related ingredients:
    # 1. From explicit pairs involving this ingredient
    related_names = []
    for item in best_with + avoid_mixing:
        if item["name"] not in related_names:
            related_names.append(item["name"])

    # 2. Fallback to same conflict_class if < 3 related ingredients
    current_class = data.get("conflict_class")
    if len(related_names) < 3 and current_class:
        for other_name, other_data in INGREDIENTS.items():
            if other_name != canonical_name and other_data.get("conflict_class") == current_class:
                if other_name not in related_names:
                    related_names.append(other_name)
                    if len(related_names) >= 3:
                        break

    # 3. Fallback to any other ingredients if still < 3
    if len(related_names) < 3:
        for other_name in INGREDIENTS.keys():
            if other_name != canonical_name and other_name not in related_names:
                related_names.append(other_name)
                if len(related_names) >= 3:
                    break

    # Construct the related ingredients records
    related_records = []
    for r_name in related_names[:5]: # limit to top 5 related ingredients
        r_data = INGREDIENTS.get(r_name, {})
        related_records.append({
            "name": r_name,
            "does": r_data.get("does", ""),
            "helps": r_data.get("helps", []),
            "when": r_data.get("when", ""),
            "conflict_class": r_data.get("conflict_class", "")
        })

    response_data = {}
    response_data.update(data)
    response_data.update({
        "name": canonical_name,
        "best_with": best_with,
        "avoid_mixing": avoid_mixing,
        "related_ingredients": related_records
    })
    return response_data

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import requests
from validate_response import validate_response

# Must match the system prompt used in the fine-tuning data (raw_train.jsonl /
# raw_valid.jsonl): the model was trained with this exact prompt, so serving
# with a different one degrades output (e.g. repeated disclaimers).
SYSTEM_PROMPT = (
    "You are a skincare guidance assistant. You provide general, educational "
    "skincare information — you are not a substitute for a dermatologist. "
    "Always include a brief disclaimer when giving routine or ingredient "
    "advice involving actives."
)

# Limits that keep requests within the 3B model's context window.
MAX_HISTORY_MESSAGES = 10      # most recent user/assistant turns sent to the model
MAX_MESSAGE_CHARS = 4000       # per message
MAX_REQUEST_MESSAGES = 200     # reject absurdly large payloads outright

class Message(BaseModel):
    # Only user/assistant turns are accepted; the system prompt is set server-side
    # so clients cannot override the model's instructions.
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)

class ChatRequest(BaseModel):
    messages: List[Message] = Field(min_length=1, max_length=MAX_REQUEST_MESSAGES)

class GoogleAuthPayload(BaseModel):
    credential: str

@app.post("/api/chat")
def chat_endpoint(payload: ChatRequest):
    # Prepend system prompt
    formatted_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    history = payload.messages[-MAX_HISTORY_MESSAGES:]
    # Trimming can leave an assistant turn first; the chat should start with the user.
    while history and history[0].role != "user":
        history = history[1:]
    if not history:
        raise HTTPException(status_code=422, detail="Conversation must contain a user message.")
    for msg in history:
        formatted_messages.append({"role": msg.role, "content": msg.content})

    # Forward to mlx_lm.server
    try:
        response = requests.post(
            "http://localhost:8080/v1/chat/completions",
            json={
                "messages": formatted_messages,
                "temperature": 0.7,
                "repetition_penalty": 1.3,
                "max_tokens": 512
            },
            headers={"Content-Type": "application/json"},
            timeout=60
        )
        response.raise_for_status()
        resp_json = response.json()
        reply = resp_json["choices"][0]["message"]["content"]
        
        # Deduplicate any repetitive disclaimer lines from model generation
        lines = reply.split("\n")
        cleaned_lines = []
        seen = set()
        for line in lines:
            stripped = line.strip()
            if stripped in seen and ("general education" in stripped.lower() or "not a diagnosis" in stripped.lower()):
                continue
            if stripped:
                seen.add(stripped)
            cleaned_lines.append(line)
        reply = "\n".join(cleaned_lines).strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error communicating with local LLM: {str(e)}")

    # Extract last user message for validation
    last_user_message = ""
    for msg in reversed(payload.messages):
        if msg.role == "user":
            last_user_message = msg.content
            break

    # Validate response
    warning = None
    if last_user_message:
        validation = validate_response(last_user_message, reply)
        if not validation["ok"]:
            warning = "\n".join(validation["warnings"])

    return {"reply": reply, "warning": warning}

@app.post("/api/auth/google")
def verify_google_token(payload: GoogleAuthPayload):
    try:
        # Verify the token with Google
        id_info = id_token.verify_oauth2_token(
            payload.credential,
            google_requests.Request(),
            GOOGLE_CLIENT_ID
        )

        email = id_info.get("email")
        name = id_info.get("name")
        picture = id_info.get("picture")

        # In a real app, you would look up/create the user in your DB here
        # and generate a session token / JWT.
        
        return {
            "success": True,
            "user": {
                "email": email,
                "name": name,
                "picture": picture
            },
            "token": "dummy-session-token-for-dev"
        }
    except ValueError as e:
        raise HTTPException(status_code=401, detail=f"Invalid Google ID token: {str(e)}")

# Let's add basic routes to serve pages if they are copied to frontend/
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
app.mount("/static", StaticFiles(directory=os.path.join(FRONTEND_DIR, "static")), name="static")


@app.get("/")
def read_home():
    home_path = os.path.join(FRONTEND_DIR, "home.html")
    if os.path.exists(home_path):
        return FileResponse(home_path)
    return {"message": "Home page not copied yet"}

@app.get("/ingredients")
def read_ingredients():
    ingredients_path = os.path.join(FRONTEND_DIR, "ingredients.html")
    if os.path.exists(ingredients_path):
        return FileResponse(ingredients_path)
    return {"message": "Ingredients page not copied yet"}

@app.get("/chat")
def read_chat():
    chat_path = os.path.join(FRONTEND_DIR, "chat.html")
    if os.path.exists(chat_path):
        return FileResponse(chat_path)
    return {"message": "Chat page not copied yet"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
