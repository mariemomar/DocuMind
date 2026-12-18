from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List
# Point to src/ folder
BASE_DIR = Path(__file__).resolve().parent.parent.parent
print(f"BASE_DIR: {BASE_DIR}")
import sys , pypdfium2

print(f"sys: {sys.executable}")
print(f"pypdfium2: {pypdfium2.__file__}")

class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    DATABASE_URL :str 
    GROQ_API_KEY :str 
    QDRANT_URL :str 

def get_settings():
    return Settings()