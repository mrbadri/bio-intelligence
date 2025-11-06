# requirements:
# pip install openai PyMuPDF tiktoken qdrant-client numpy nltk

import numpy as np
from nltk.tokenize import sent_tokenize
import os
import fitz  # PyMuPDF
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance
from openai import OpenAI
import tiktoken
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

OPENAI_API_KEY = ""
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# --------- helpers ----------


def extract_text_from_pdf(path):
    doc = fitz.open(path)
    texts = []
    for page_index in range(len(doc)):
        page = doc[page_index]
        txt = page.get_text("text") or ""
        texts.append((page_index + 1, txt))  # keep page number
    doc.close()
    return texts

# simple chunker: join sentences until token limit


# def chunk_texts(page_texts, max_tokens=500, tokenizer_name="cl100k_base"):
#     enc = tiktoken.get_encoding(tokenizer_name)
#     chunks = []
#     for page_num, txt in page_texts:
#         sents = sent_tokenize(txt)
#         cur = ""
#         for s in sents:
#             if len(enc.encode(cur + " " + s)) > max_tokens:
#                 chunks.append({"page": page_num, "text": cur.strip()})
#                 cur = s
#             else:
#                 cur = (cur + " " + s).strip()
#         if cur:
#             chunks.append({"page": page_num, "text": cur.strip()})
#     return chunks


def chunk_texts(
    page_texts,
    max_tokens=500,
    overlap_sentences=1,
    tokenizer_name="cl100k_base"
):
    """
    page_texts: لیستی از (page_num, text)
    - چانک‌ها بر اساس جمله ساخته می‌شوند.
    - هیچ جمله‌ای نصف نمی‌شود.
    - بین چانک‌ها overlap بر اساس تعداد جمله وجود دارد.
    """
    enc = tiktoken.get_encoding(tokenizer_name)
    chunks = []

    for page_num, txt in page_texts:
        # جمله‌بندی
        sents = sent_tokenize(txt)
        if not sents:
            continue

        current_sents = []
        current_text = ""

        for s in sents:
            s = s.strip()
            if not s:
                continue

            # طول جمله به‌تنهایی
            s_tokens = len(enc.encode(s))

            # اگر خود جمله از max_tokens بزرگ‌تر بود:
            # آن را به عنوان یک چانک مستقل ذخیره می‌کنیم (و نصفش نمی‌کنیم)
            if s_tokens > max_tokens:
                # اگر قبلش چیزی در current_sents هست، اول آن را ذخیره کن
                if current_sents:
                    chunks.append({
                        "page": page_num,
                        "text": current_text.strip()
                    })
                    current_sents = []
                    current_text = ""

                chunks.append({
                    "page": page_num,
                    "text": s  # جملهٔ خیلی بزرگ، به‌تنهایی
                })
                continue

            # در حالت عادی: سعی می‌کنیم جمله را به چانک فعلی اضافه کنیم
            candidate_sents = current_sents + [s]
            candidate_text = " ".join(candidate_sents).strip()
            candidate_tokens = len(enc.encode(candidate_text))

            if candidate_tokens <= max_tokens:
                # جا داریم، جمله را اضافه کن
                current_sents.append(s)
                current_text = candidate_text
            else:
                # جا نداریم → چانک فعلی را ببند
                if current_sents:
                    chunks.append({
                        "page": page_num,
                        "text": current_text.strip()
                    })

                # هم‌پوشانی: آخرین overlap_sentences جمله از چانک قبلی را نگه دار
                if overlap_sentences > 0 and len(current_sents) > 0:
                    overlap = current_sents[-overlap_sentences:]
                else:
                    overlap = []

                current_sents = overlap + [s]
                current_text = " ".join(current_sents).strip()

        # چانک آخر هر صفحه
        if current_sents:
            chunks.append({
                "page": page_num,
                "text": current_text.strip()
            })

    return chunks


def get_embedding_openai(text, model="text-embedding-3-large"):
    r = openai_client.embeddings.create(model=model, input=text)
    return r.data[0].embedding


# --------- Vector DB (Qdrant) setup ----------
qclient = QdrantClient(url="http://localhost:6333")  # change if remote
COLLECTION = "bio_v2"
try:
    qclient.get_collection(collection_name=COLLECTION)
except Exception:
    # Collection doesn't exist, create it
    qclient.create_collection(
        collection_name=COLLECTION,
        # size depends on embedding model
        vectors_config=VectorParams(size=3072, distance=Distance.COSINE)
    )

# --------- index a PDF ----------


def index_pdf(path, doc_id):
    pages = extract_text_from_pdf(path)
    chunks = chunk_texts(pages, max_tokens=500)
    points = []
    for i, c in enumerate(chunks):
        emb = get_embedding_openai(c["text"])
        # Convert string ID to integer using hash (ensure positive)
        point_id = abs(hash(f"{doc_id}_chunk_{i}")) % (2**63)
        points.append({
            "id": point_id,
            "vector": emb,
            "payload": {"doc_id": doc_id, "page": c["page"], "text": c["text"]}
        })
    qclient.upsert(collection_name=COLLECTION, points=points)
    return len(points)

# --------- query pipeline ----------


def query_pdf(user_question, top_k=10):
    q_emb = get_embedding_openai(user_question)
    hits = qclient.query_points(
        collection_name=COLLECTION,
        query=q_emb,
        limit=top_k
    )

    if not hits.points:
        return {"answer": "متاسفم — اطلاعات کافی در منابع موجود نیست.", "sources": []}

    # فقط برای دیباگ – ببین چی داره برمی‌گرده
    for h in hits.points:
        print("Score:", h.score)
        print("Page:", h.payload.get("page"))
        print("Snippet:", h.payload.get("text", "")[:200])
        print("-" * 40)

    good_chunks = [h.payload for h in hits.points]

    context = "\n\n---\n".join(
        [f"[page {c['page']}]\n{c['text']}" for c in good_chunks]
    )

    system = """You are an assistant that MUST answer only using the provided source texts.

    You MAY:
    - combine information from multiple parts of the sources,
    - summarize, interpret, and explain concepts in your own words,

    but you MUST NOT:
    - invent new facts that are not supported by the sources,
    - use outside knowledge.

    If there is absolutely no relevant information in the sources to answer the question,
    reply exactly: "متاسفم — اطلاعات کافی در منابع موجود نیست."

    When answering, cite the page numbers like [page 3] next to sentences that come from that page.
    Answer in clear Persian.
    """

    user_prompt = f"""
    Context:
    {context}

    Question:
    {user_question}

    Instruction:
    - براساس متن‌های بالا، به سؤال پاسخ بده.
    - اگر لازم بود، از چند صفحه مختلف، اطلاعات را ترکیب کن.
    - جواب را به‌صورت کوتاه و شفاف به فارسی بنویس.
    - هر جا لازم است، شماره صفحه را به‌صورت [page X] بیاور.
    """

    resp = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=512,
        temperature=0.0
    )
    answer = resp.choices[0].message.content
    return {"answer": answer, "sources": [c["page"] for c in good_chunks]}


# Usage:
index_pdf("data/bio.pdf", "bio_v2")
res = query_pdf(""" 
نتیجه ی انتشار یک ماده چیست؟
""")
print(res)
