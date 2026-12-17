"""LESSON 12 - EVALUATE ANSWERS.   Code: rag/advanced.py, faithfulness()   (needs an AI model)

Lesson 8 measured search. Now measure the whole chain, with three separate numbers:
  retrieval     was the right file found, and how high? (reciprocal rank)
  correctness   does the answer contain the expected fact?
  faithfulness  is every claim supported by the sources? (a model is the judge)
Separate numbers tell you WHERE it goes wrong:
  bad retrieval                   -> fix chunking or search
  good retrieval, bad answer      -> fix the prompt or the model
  correct but unfaithful          -> the model used its memory, which will fail one day

TRY IT
  1. Add your own questions, including some that the files can't answer.
  2. Check five verdicts of the judge by hand. Do you agree with it?

INTERVIEW: "How do you know your RAG system works?" This lesson is the answer.
"""
from _setup import load_samples, title

from rag import advanced, llm, pipeline

# (question, the file with the answer, a fact that a right answer must contain)
QUESTIONS = [
    ("How many days of annual leave do I get?", "employee_handbook.pdf", "18"),
    ("What is the notice period for permanent employees?", "employee_handbook.pdf", "60"),
    ("What is the total of invoice INV-2044?", "invoice_scan.png", "43,500"),
    ("When is the public launch of the mobile app?", "project_notes.docx", "14 September"),
    ("Where can visitors park?", "visitor_rules_scanned.pdf", "B2"),
]
documents = load_samples()
scores = []
try:
    for question, file, fact in QUESTIONS:
        result = pipeline.retrieve(question, [], documents)
        if result.error:
            raise llm.LLMError(result.error)
        answer = "".join(pipeline.answer(result))
        rank = advanced.reciprocal_rank([h.name for h in result.hits], file)
        correct = fact.lower() in answer.lower()
        faithful, claims = advanced.faithfulness(answer, result.prompt)
        scores.append((rank, correct, faithful))
        title(question)
        print(answer)
        shown = "no claims" if faithful is None else f"{faithful:.0%}"
        print(f"-> reciprocal rank {rank:.2f}, correct: {correct}, faithful: {shown}")
        for ok, claim in claims:
            if not ok:
                print("   NOT SUPPORTED:", claim)
    judged = [f for _, _, f in scores if f is not None]
    title("Average")
    print(f"MRR {sum(s[0] for s in scores) / len(scores):.2f}, correct {sum(s[1] for s in scores)}/{len(scores)}"
          + (f", faithful {sum(judged) / len(judged):.0%}" if judged else ""))
except llm.LLMError as e:
    print(e)
