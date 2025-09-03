# Use redis.asyncio for Python 3.12+ compatibility
import redis.asyncio as aioredis  # type: ignore
import json
import uuid
import asyncio
from typing import Optional
import os
import traceback
from src.config import config  # Ensure this handles loading .env
 
SESSION_TTL = 60 * 60  # 60 minutes
 
# Set up dynamic logging paths
LOG_DIR = os.getenv("LOG_DIR", "./logs")
os.makedirs(LOG_DIR, exist_ok=True)  # Ensure directory exists
REDIS_LOG_PATH = os.path.join(LOG_DIR, "redis_debug.log")
CHUNK_LOG_PATH = os.path.join(LOG_DIR, "chunk_debug.log")
 
def validate_session_id(session_id: str) -> str:
    try:
        uuid_obj = uuid.UUID(session_id)
        return str(uuid_obj)
    except Exception:
        raise ValueError("Invalid session_id format. Must be a UUID.")
 
class SessionManager:
    def __init__(self, redis_url: str):
        self.redis_url = redis_url
        self.redis = None  # type: ignore
 
    async def connect(self):
        # Check if already connected and working
        if self.redis is not None:
            try:
                await self.redis.ping()
                print("[INFO] Redis already connected and working. Skipping reconnect.")
                return
            except Exception as e:
                print(f"[WARNING] Existing Redis connection not working: {e}. Reconnecting...")
                self.redis = None
        
        try:
            print(f"[INFO] Connecting to Redis at {self.redis_url}")
            self.redis = await aioredis.from_url(self.redis_url, decode_responses=True)
            # Test the connection
            await self.redis.ping()
            print("[INFO] Redis connection established and tested successfully")
        except Exception as e:
            print(f"[ERROR] Failed to connect to Redis: {e}")
            self.redis = None
            raise
 
    async def close(self):
        if self.redis:
            await self.redis.close()
 
    async def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        await self.redis.set(f"session:{session_id}", json.dumps({}), ex=SESSION_TTL)
        return session_id
 
    async def refresh_session(self, session_id: str):
        session_id = validate_session_id(session_id)
        if not self.redis:
            raise RuntimeError("Redis client not connected.")
        await self.redis.expire(f"session:{session_id}", SESSION_TTL)
 
    async def store_doc_chunks(self, session_id: str, chunk_embeddings, chunk_texts, chunk_metadata=None):
        session_id = validate_session_id(session_id)
 
        try:
            with open(REDIS_LOG_PATH, "a") as f:
                f.write(f"[CALL] store_doc_chunks: session_id={session_id}, num_chunks={len(chunk_texts)}, sample_text={chunk_texts[0][:100] if chunk_texts else 'EMPTY'}\n")
        except Exception as e:
            print(f"[ERROR] Failed to log store_doc_chunks call: {e}")
 
        if not self.redis:
            error_msg = f"[ERROR] Redis client not connected when storing chunks for session {session_id}. Redis object: {self.redis}"
            print(error_msg)
            print(f"[DEBUG] Redis URL: {self.redis_url}")
            print(f"[DEBUG] Session manager object: {self}")
            
            # Try to reconnect
            try:
                print("[DEBUG] Attempting to reconnect Redis...")
                await self.connect()
                print(f"[DEBUG] Reconnect result: {self.redis}")
                if not self.redis:
                    raise RuntimeError("Redis reconnection failed - client is still None")
            except Exception as reconnect_error:
                error_msg += f"\n[ERROR] Reconnection failed: {reconnect_error}"
                print(error_msg)
                try:
                    with open(REDIS_LOG_PATH, "a") as f:
                        f.write(error_msg + "\n")
                except Exception as e:
                    print(f"[ERROR] Failed to write redis_debug.log: {e}")
                raise RuntimeError(error_msg)
            
            try:
                with open(REDIS_LOG_PATH, "a") as f:
                    f.write(error_msg + "\n")
            except Exception as e:
                print(f"[ERROR] Failed to write redis_debug.log: {e}")
            
            if not self.redis:
                raise RuntimeError(error_msg)
 
        data = {
            "chunks": [
                {
                    "embedding": emb,
                    "text": txt,
                    **(chunk_metadata[i] if chunk_metadata and i < len(chunk_metadata) else {})
                }
                for i, (emb, txt) in enumerate(zip(chunk_embeddings, chunk_texts))
            ]
        }
 
        try:
            with open(CHUNK_LOG_PATH, "a") as f:
                f.write(f"[STORE] Session: {session_id}\n")
                for i, (emb, txt) in enumerate(zip(chunk_embeddings, chunk_texts)):
                    f.write(f"Chunk {i}:\nText: {txt[:100]}\nEmbedding (first 5): {emb[:5]}...\n\n")
                f.write("\n---\n")
        except Exception as e:
            print(f"[ERROR] Failed to write chunk_debug.log: {e}")
 
        try:
            await self.redis.set(f"session:{session_id}", json.dumps(data), ex=SESSION_TTL)
            log_msg = f"[INFO] Stored {len(chunk_embeddings)} chunks in Redis for session {session_id}."
            print(log_msg)
            with open(REDIS_LOG_PATH, "a") as f:
                f.write(log_msg + "\n")
        except Exception as e:
            error_msg = f"[ERROR] Failed to store chunks in Redis for session {session_id}: {e}\n{traceback.format_exc()}"
            print(error_msg)
            try:
                with open(REDIS_LOG_PATH, "a") as f:
                    f.write(error_msg + "\n")
            except Exception as e2:
                print(f"[ERROR] Failed to write redis_debug.log: {e2}")
            raise
 
    def print_redis_check_instructions(self, session_id: str):
        print(f"\nTo check Redis for your session key, run this in your terminal:")
        print(f"redis-cli GET 'session:{session_id}'\n")
 
    async def get_doc_chunks(self, session_id: str) -> Optional[list]:
        session_id = validate_session_id(session_id)
        if not self.redis:
            raise RuntimeError("Redis client not connected.")
        val = await self.redis.get(f"session:{session_id}")
        if val:
            data = json.loads(val)
            print(f"[DEBUG] Retrieved {len(data.get('chunks', []))} chunks from Redis for session {session_id}.")
            try:
                with open(REDIS_LOG_PATH, "a") as f:
                    f.write(f"[RETRIEVE] Session: {session_id}, Chunks: {len(data.get('chunks', []))}\n")
            except Exception as e:
                print(f"[ERROR] Failed to write redis_debug.log: {e}")
            return data.get("chunks", [])
        print(f"[DEBUG] No chunks found in Redis for session {session_id}")
        try:
            with open(REDIS_LOG_PATH, "a") as f:
                f.write(f"[RETRIEVE] Session: {session_id}, Chunks: 0\n")
        except Exception as e:
            print(f"[ERROR] Failed to write redis_debug.log: {e}")
        return []
 
    async def append_chat_history(self, session_id: str, message: dict):
        session_id = validate_session_id(session_id)
        key = f"chat_history:{session_id}"
        if not self.redis:
            raise RuntimeError("Redis client not connected.")
        val = await self.redis.get(key)
        history = json.loads(val) if val else []
        history.append(message)
        await self.redis.set(key, json.dumps(history), ex=SESSION_TTL)
 
    async def get_chat_history(self, session_id: str) -> list:
        session_id = validate_session_id(session_id)
        key = f"chat_history:{session_id}"
        if not self.redis:
            raise RuntimeError("Redis client not connected.")
        val = await self.redis.get(key)
        return json.loads(val) if val else []
 
# Instantiate a global session_manager for use throughout the app
session_manager = SessionManager(
    redis_url=f"redis://{config.REDIS_HOST}:{config.REDIS_PORT}/0"

)
 
# Optionally, add a helper to connect at startup (to be called from main app)
async def init_session_manager():
    await session_manager.connect()