"""LESSON 13 - AGENTIC RAG.   Code: rag/advanced.py, agent()   (needs an AI model)

The question below needs two different places: a policy in a PDF and numbers in a spreadsheet.
Normal RAG searches once and hopes. An agent works in a loop:
  decide -> act (search or SQL) -> look at the result -> decide again ... -> answer
Frameworks such as LangGraph add a lot around this, but the core is the loop you see here.

TRY IT
  1. Ask a question that depends on an earlier result.
  2. Set max_steps=2. What happens?
  3. Small models often fail here. Compare a small local model with a larger one.

INTERVIEW: "When would you NOT use an agent?" (Think of cost, waiting time and predictability.)
"""
import sys

from _setup import load_samples, title

from rag import advanced, llm

question = " ".join(sys.argv[1:]) or ("Which region had the highest sales, and up to what daily amount "
                                      "are meals covered on a business trip there?")
title(question)
try:
    for number, step in enumerate(advanced.agent(question, load_samples()), start=1):
        print(f"\nStep {number}. {step.action}: {step.text}")
        if step.result:
            print("   " + step.result[:400].replace("\n", "\n   "))
except llm.LLMError as e:
    print(e)
