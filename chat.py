import os
import requests
from vector_engine import VectorEngine
from dotenv import load_dotenv

load_dotenv()

MAX_HISTORY = 10


class DocumentQABot:
    def __init__(self, save_context=True):
        
        print("Initializing QA Bot...")
        print("Loading Vector Database")
        self.db = VectorEngine()
        
        if save_context:
            self.chat_history = [] # just to model have it's context

    def generate_prompt(self, query: str, contexts: list) -> str:
        
        """Constructs the strict prompt structure for the LLM."""
        context_text = "\n\n---\n\n".join(
            [f"Source Document: {c['doc_id']}\nText: \n{c['text']}" for c in contexts]
        )

        history_context = "\n\n---\n\n".join(
            [f"User: {que}\nAssistant: {ans}" for que,ans in self.chat_history]
        )

        prompt = f"""You are an advanced RAG (Retrieval-Augmented Generation) assistant.
        You have full access to the user's documents via the CONTEXT block below.
        
        CRITICAL RULES:
        1. Every piece of context has a "Source Document" ID (which contains the filename). 
        2. If the user asks for the file name, location, or source, you MUST answer using the "Source Document" ID. Do NOT say you cannot access files.
        3. Use ONLY the extracted document context to answer. 
        4. If the answer is not contained in the context, explicitly state "I cannot find the answer in the provided documents" and do not hallucinate an answer.
        5. If the user asks for the "first", "last", "latest", or "newest" document, look at the timestamps in the [METADATA] block to determine chronological order before answering.
        6. DO NOT generate fake questions or continue the chat history pattern. Output ONLY the answer to the current USER QUERY.
        
        CONTEXT:
        {context_text}

        CHAT HISTORY:
        {history_context}        
        
        USER QUERY:
        {query}
        
        ANSWER:"""

        return prompt
    
    def ask(self, query: str) -> dict:
        
        """The main RAG logic loop."""
        results = self.db.search(query, top_k=5)

        if not results:
            
            return {
                "answer": "My database is currently empty. Please ingest some documents first.",
                "sources": []
            }
        
        prompt = self.generate_prompt(query, results)
        answer = self.call_llm(prompt)
        
        self.chat_history.append((query, answer))
        if len(self.chat_history) > MAX_HISTORY:
            self.chat_history.pop(0)

        unique_sources = list(set([res['doc_id'] for res in results]))

        return {
            "answer": answer, 
            "sources": unique_sources
        }
    
    def call_llm(self, prompt: str) -> str:
        """
        TODO: Connect your preferred LLM here.
        This is where you will make the API call to OpenAI, Gemini, 
        or a local model via HuggingFace/Ollama.
        """
        print("\nThinking...")
        
        try:
            response = requests.post('http://127.0.0.1:11434/api/generate', json={
              'model': "phi3:latest",
              'prompt': prompt,
              'stream': False, # True for Typewriter effect
            })

            if response.status_code == 200:
                return response.json()['response']
            else:
                return f"Error from Ollama: {response.text}"
        
        except requests.exceptions.ConnectionError:
            return "Failed to connect. Please ensure Ollama is running in the background"
        
        except Exception as e:
            return f"An unexpected error occurred: {e}"
        
_global_bot: DocumentQABot = None

def _get_bot() -> DocumentQABot:
    global _global_bot
    
    if _global_bot is None:
        print("[SYSTEM] Booting up Global AI Brain...")
        _global_bot = DocumentQABot()

    return _global_bot

def get_bot_answer(user_question: str) -> dict:
    
    """This is the function api.py will import and call."""
    return _get_bot().ask(user_question)

if __name__ == "__main__":
    bot = _get_bot()
    print("\nBot is ready! (Type 'exit' to quit)")

    try:
        while True:
            user_input = input("\nAsk a question about your documents: ")
            if user_input.lower() in ['exit', 'quit']:
                break
                
            
            response = bot.ask(user_input)
            print(f"\n[AI] Bot Answer: {response['answer']}")
            print(f"[Sources]: {response['sources']}")

    finally:
        print("\n[INFO] Chat Session has ended.")