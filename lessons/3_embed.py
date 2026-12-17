"""LESSON 3 - EMBED.   Code: rag/embedder.py

An embedding model turns text into a list of numbers (a vector). Texts with a similar
meaning get vectors that point in a similar direction. The dot product of two vectors
of length 1 measures that: higher means more similar.

TRY IT
  1. Write your own sentences. Can you find a pair that fools the model?
  2. Compare "The invoice was paid" with "The invoice was not paid". Surprised?
  3. Compare the codes "INV-2044" and "INV-2045". This is why lesson 5 adds keyword search.

CHECK YOURSELF: why can't you compare vectors from two different embedding models?
"""
from _setup import title

from rag import embedder

question = "How many holidays do I get?"
sentences = [
    "Employees receive 18 days of paid annual leave.",
    "Take time off to rest; vacation must be approved by your manager.",
    "The office closes at 7 pm on Fridays.",
    "Quarterly revenue grew by 12 percent.",
]
vectors = embedder.embed_chunks(sentences)
question_vector = embedder.embed_question(question)

title("What a vector looks like")
print(f"{len(question_vector)} numbers, starting with {question_vector[:6].round(3)}")

title(f"Similarity to: {question}")
for score, sentence in sorted(zip(vectors @ question_vector, sentences), reverse=True):
    print(f"{score:.3f}  {sentence}")
