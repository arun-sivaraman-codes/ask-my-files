"""LESSON 6 - GENERATE.   Code: rag/pipeline.py (PART 2 and 3) and rag/llm.py

Now the trick behind the name: Retrieval-AUGMENTED Generation. We paste the found chunks
into the prompt and ask the model to answer from them only. The model learned nothing
new; it is an open-book exam. This lesson needs an AI model (see the README).

TRY IT
  1. Read the printed prompt. Could YOU answer the question from it?
  2. Ask something that isn't in the files. Does the model admit it?
  3. In ANSWER_RULES delete the first rule, then repeat number 2.

CHECK YOURSELF: an answer is wrong. How do you tell if search or the model is to blame?
"""
import sys

from _setup import load_samples, title

from rag import llm, pipeline

question = " ".join(sys.argv[1:]) or "Can I work from home, and how often?"
result = pipeline.retrieve(question, [], load_samples())

title("The prompt")
print(result.prompt)
title("The answer")
try:
    for piece in pipeline.answer(result):
        print(piece, end="", flush=True)
    print()
except llm.LLMError as e:
    print(e)
