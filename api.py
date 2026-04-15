from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi import Form
import json
import shutil
import os
from chat import get_bot_answer

from build_db import ingest_directory

app = FastAPI(title='StudentRAG Graph API')

os.makedirs("student_documents", exist_ok=True)
app.mount("/documents", StaticFiles(directory="student_documents"), name="documents")

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = []

@app.post('/upload/')
async def upload_document(background_tasks: BackgroundTasks, 
                          file: UploadFile = File(...),
                          user_profile_json: str = Form("{}")):
    
    """Uploads a file and triggers the background batch processor."""
    
    os.makedirs("student_documents", exist_ok=True)
    file_path = os.path.join('student_documents', file.filename)


    with open(file_path, 'wb') as buffer:
        shutil.copyfileobj(file.file, buffer)

    user_profile = json.loads(user_profile_json)
    background_tasks.add_task(ingest_directory, directory="student_documents", max_threads=4, frontend_profile=user_profile)
    return {"status": "success", "message": f"{file.filename} Uploaded and added to processing queue."}

@app.post('/chat/', response_model=ChatResponse)
async def chat_with_bot(request: ChatRequest):
    """Receives a message from the frontend, asks Phi-3, and returns the answer."""
    print(f"[API] Received query: {request.question}")
    
    response_data = get_bot_answer(request.question) 

    return ChatResponse(
        answer=response_data["answer"],
        sources=response_data["sources"]
    )
