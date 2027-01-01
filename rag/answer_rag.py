import os
import sys

sys.path.insert(0, "rag")
from google import genai
from retrieve import retrieve

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def answer_rag(question):
    hits = retrieve(question, top_k=2)
    context = "\n".join(f"[{path}] {text}" for _, path, text in hits)
    prompt = (
        "只基于下面文档回答问题，文档没有就说无法回答，不要编造。"
        "回答末尾标注出处文件名。\n"
        f"文档：\n{context}\n问题：{question}"
    )
    result = client.models.generate_content(
        model="gemini-3.5-flash-lite", contents=prompt
    )
    return result.text


if __name__ == "__main__":
    print(answer_rag("为什么 channel_3 占比最高"))
    print(answer_rag("MMM 和 last-touch 有什么区别"))
