"""
retrieval_demo.py - Week 1 baseline: chunk a document, retrieve best chunk per claim.
Runs on a SYNTHETIC filing excerpt (fictional 'Example Corp'), not real SEC data.
Retrieval = TF-IDF cosine baseline; embeddings + ChromaDB replace it in Week 2.
"""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FILING = """
Item 7. Management's Discussion. Total net revenue for fiscal 2025 was 4.20 billion dollars, an increase of 9 percent compared to fiscal 2024.
Services revenue grew 14 percent year over year, driven by subscription renewals and higher enterprise contract volume.
Gross margin was 41 percent in fiscal 2025 compared to 43 percent in fiscal 2024, reflecting higher component and logistics costs.
Operating expenses were 1.10 billion dollars. Research and development spending increased 6 percent to 520 million dollars.
As of the end of fiscal 2025 the company held 890 million dollars in cash and cash equivalents and had no outstanding long-term debt.
The company repurchased 150 million dollars of common stock during fiscal 2025 under its existing authorization.
"""

def chunk(text):
    return [s.strip() for s in re.split(r"(?<=\.)\s+(?=[A-Z])", text.strip()) if len(s.strip()) > 30]

chunks = chunk(FILING)
vec = TfidfVectorizer(stop_words="english").fit(chunks)
M = vec.transform(chunks)

claims = [
    "Revenue grew 9 percent this year.",
    "We ended the year with zero debt.",
    "Gross margin expanded to 45 percent.",
    "We opened three new offices in Asia.",
]

print(f"[ingest] chunks created: {len(chunks)}")
print("-" * 60)
for c in claims:
    sims = cosine_similarity(vec.transform([c]), M)[0]
    i = sims.argmax()
    print(f"CLAIM : {c}")
    print(f"TOP-1 : chunk #{i}  score={sims[i]:.2f}")
    print(f"        {chunks[i][:95]}...")
    print()
