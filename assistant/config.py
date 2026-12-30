"""All settings in one place."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
IMAGES = DATA / "images"
MODEL_PATH = ROOT / "models" / "cnn.pt"
MODEL_METRICS = ROOT / "models" / "cnn_metrics.json"
CACHE = ROOT / ".cache"
RESULTS = ROOT / "results"


def env(name, default=""):
    return (os.getenv(name) or default).strip()


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
OLLAMA_URL = env("OLLAMA_URL", "http://localhost:11434")
PUBMED_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# "strong" is used for verification and the report, "fast" for the simpler steps.
# Two models also means two separate daily quotas on Groq's free plan.
GROQ_MODELS = {
    "strong": env("GROQ_MODEL_STRONG", "openai/gpt-oss-120b"),
    "fast": env("GROQ_MODEL_FAST", "openai/gpt-oss-20b"),
}
GEMINI_MODELS = [env("GEMINI_MODEL", "gemini-3.8-flash"),
                 env("GEMINI_MODEL_BACKUP", "gemini-3.5-flash-lite")]
OLLAMA_MODEL = env("OLLAMA_MODEL", "gpt-oss:20b")

IMAGE_SIZE = 64
# If the CNN's pneumonia probability is between these two, we call it "uncertain".
UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.35, 0.65
MAX_REVIEWS = 1       # how many times the verifier may send work back
MAX_RETRIES = 3       # tries per API call
MAX_WAIT = 65         # longest rate-limit wait (seconds) before using a fallback

DISCLAIMER = ("Educational prototype using public or synthetic records. This is NOT a medical "
              "diagnosis and must not be used to make decisions about anyone's care.")
