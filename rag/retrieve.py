import glob
import math
import os

from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-embedding-001"


def embed(text):
    result = client.models.embed_content(model=MODEL, contents=text)
    return result.embeddings[0].values


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm


def load_chunks():
    chunks = []
    for path in sorted(glob.glob("rag/docs/*.md")):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#"):
                chunks.append((path, line))
    return chunks


def retrieve(question, top_k=2):
    chunks = load_chunks()
    q_vec = embed(question)
    scored = [(cosine(q_vec, embed(text)), path, text) for path, text in chunks]
    scored.sort(reverse=True)
    return scored[:top_k]


if __name__ == "__main__":
    for score, path, text in retrieve("为什么 channel_3 占比最高"):
        print(f"{score:.3f} {path} {text}")
