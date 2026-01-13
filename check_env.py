from dotenv import load_dotenv
import os

load_dotenv()  # <-- THIS IS REQUIRED

print("TRACING:", os.getenv("LANGCHAIN_TRACING_V2"))
print("PROJECT:", os.getenv("LANGCHAIN_PROJECT"))
