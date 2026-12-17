# RAG interview guide

Answer aloud first, then read the short answer. Point to your own project whenever you can: "I built this, and here is what I saw" beats a definition. Fill in your own numbers from the lessons where you see ✏️.

## Your project in one minute

> I built a RAG app from scratch in Python, without a framework, to understand each part. It reads PDFs, scans, images and Office files, and uses hybrid search with rank fusion and an optional reranker. Spreadsheets take a separate path: the model writes SQL, because retrieval can't calculate totals. I measure retrieval and answers separately. On my test set, ✏️ changed hit@1 from ✏️ to ✏️.

## Basics

**1. What is RAG and why use it?**
Find relevant text first, then let the model answer from it. It gives the model private or recent knowledge, makes answers checkable through citations, and reduces hallucination. It doesn't remove it. *Lesson 6*

**2. RAG, fine-tuning or a long prompt?**
RAG is for knowledge that changes or must be cited. Fine-tuning is for behaviour: style, format, a narrow task. It's a poor way to add facts. If everything fits in the prompt, try that first, but you pay for all those tokens each time, and it stops working as the files grow. They can be combined.

**3. How do you choose the chunk size?**
By measuring. Small chunks match precisely but lack context. Big chunks have context, but one vector must represent several topics. Start at one or two paragraphs with some overlap, cut at natural boundaries, then test. *Lessons 2 and 8*

**4. What is an embedding? Why cosine similarity?**
A vector that represents meaning. Cosine compares direction and ignores length. With vectors of length 1 it equals the dot product, which is faster to compute. *Lesson 3*

**5. Where do embeddings fail?**
Exact codes and names, negation ("paid" and "not paid" look alike), numbers, and jargon the model never saw. *Lesson 3*

**6. Why hybrid search, and how do you merge the results?**
Meaning search handles synonyms, keyword search (BM25) handles exact terms. Their scores have different scales, so I merge the ranks with Reciprocal Rank Fusion: the sum of 1 / (60 + rank). *Lesson 5*

**7. How does BM25 work?**
A chunk scores higher when it contains the question's words, when those words are rare in the collection, and when the chunk is short. Repeating a word helps less each time.

## Advanced retrieval

**8. Bi-encoder or cross-encoder?**
A bi-encoder embeds question and chunk separately, so chunk vectors are made in advance and search is fast. A cross-encoder reads both together: more accurate, but it runs once per pair. So retrieve about 20 to 100 with the first and rerank with the second. *Lesson 9*

**9. How do HNSW and IVF work?**
Both avoid comparing with every vector. IVF groups vectors into cells and searches the nearest ones; `n_probe` trades speed for recall. HNSW walks a layered graph of neighbours towards the query; `ef_search` does the same trade. HNSW usually has the better speed and recall, but uses more memory. *Lesson 11*

**10. Answers got worse after you moved to a vector database. Why?**
Possibly recall lost to the approximate index. Compare it with exact search on a sample. Other suspects: another distance measure, vectors that aren't normalised, a filter applied after the search, or a different embedding model. *Lesson 11*

**11. What are multi-query and HyDE?**
Multi-query searches with several wordings and merges the results. HyDE searches with an invented answer, because it's worded like a document. Both add a model call and waiting time, and HyDE can mislead when the model invents something off-topic. *Lesson 10*

**12. A chunk says "It rose by 3%". What rose?**
The chunk lost its context. Fixes: put the file name and heading in front of the chunk before embedding, let a model write a one-line context for each chunk (contextual retrieval), or search small chunks and give the model the surrounding section (small-to-big). *This app embeds the file name with each chunk: see `build_index`.*

**13. The top results are nearly identical. What now?**
Remove duplicates, or use Maximal Marginal Relevance: choose chunks that are relevant and also different from those already chosen.

**14. When is GraphRAG worth it?**
For questions about relations across many documents, or about the whole collection ("what are the main themes?"). Building and updating the graph is expensive, so first show that normal retrieval fails.

**15. How do you handle tables and spreadsheets?**
Retrieval returns a few rows, so totals come out wrong. I load sheets into a database and let the model write read-only SQL. In my sample file, the passages that search found held only a small part of the 240 rows. *Lesson 7*

**16. How do you handle images and scans?**
OCR gives the words, a vision model gives a description, and both are indexed as text. The alternative is a multimodal embedding model that puts images and text in one vector space. *Lesson 1*

## Evaluation

**17. How do you know that your RAG works?**
I measure each stage. Retrieval: hit@k, recall@k and MRR. Generation: correctness against a known answer, and faithfulness to the sources. Then I change one thing at a time. *Lessons 8 and 12*

**18. An answer is wrong. How do you debug it?**
Follow the data. Is the fact in the extracted text? Is it in a chunk? Did search find that chunk? Is it in the prompt? Did the model ignore it? The first "no" is the bug. *In the app: the Chunks tab, then "How this answer was made".*

**19. Can you trust a model as the judge?**
As a trend, yes; blindly, no. Compare its verdicts with human ones on a sample, ask for narrow yes/no checks per claim, and know its biases, such as a liking for longer answers.

**20. Where do test questions come from?**
Real user questions are best. A model can write some from your documents, but those are often too easy because they reuse the document's words. Include questions that the files can't answer.

## Production

**21. How do you reduce hallucination?**
Better retrieval first. Then: answer only from the sources, allow "I couldn't find it", require citations, check that the cited source supports the claim, and measure faithfulness.

**22. Does more context always help?**
No. Irrelevant chunks distract the model, and facts in the middle of a long prompt are used less reliably ("lost in the middle"). Fewer, better chunks often win, and cost less. *Lesson 5, `TOP_K`*

**23. What is indirect prompt injection?**
Instructions hidden in a document that the model reads. No prompt fully prevents it, so limit what the model can do: read-only tools, least privilege, and a human check before anything risky. *Lesson 14*

**24. How do you make sure that people only see what they may see?**
Filter by permission inside the search query, so a forbidden chunk never reaches the model. Telling the model to keep a secret isn't access control. Watch caches too: a cached answer can leak to another user. *Lesson 14*

**25. It's too slow or too expensive. What do you do?**
Measure each stage first. Then: stream the answer, send fewer tokens, use a smaller model for simple steps, rerank fewer candidates, run independent steps at the same time, and cache. A semantic cache answers similar questions from earlier ones, but a too-loose match gives wrong answers.

**26. How do you keep the index up to date?**
Detect changes with a hash, re-embed only what changed, and delete old chunks together with the document. *`sha256` in `pipeline.py`*

**27. You want a new embedding model. What is the catch?**
Vectors from two models can't be compared, so everything must be embedded again. Build the new index next to the old one, compare both on your test set, then switch. *This app stores the model name with each document.*

**28. When would you use an agent?**
When a question needs several steps, or the next search depends on the last result. It costs more, takes longer and is harder to predict, so limit the steps and keep simple questions on the simple path. *Lesson 13*

**29. Which framework or vector database would you choose?**
Frameworks save time on connectors and standard flows, but hide the prompts and add dependencies. For storage, start with what you already run, such as Postgres with pgvector. Move to a dedicated database when scale, filtering or speed demands it.

**30. How would you offer RAG as a service?**
As an HTTP API, separate from any screen. Mine has endpoints for files and questions, checks input with Pydantic, returns sources with each answer, and can stream. For production I'd add sign-in, rate limits and background jobs for uploads. *Lesson 15*

**31. `async def` or `def` in FastAPI?**
`async def` when the function mostly waits and uses libraries that support `await`. A plain `def` for blocking or heavy work, because FastAPI runs it in a thread. Blocking code inside `async def` freezes every other request. For heavy CPU work, use separate worker processes. *Lesson 15*

## Design question: RAG for 1 million company documents

Draw it in this order, and talk about trade-offs:

1. **Ask first.** Who uses it? How fresh must it be? Which languages? What does a wrong answer cost?
2. **Ingest.** A queue with workers, retries, change detection, and a list of files that failed.
3. **Index.** Chunks with metadata (owner, date, permissions), vectors plus BM25, an HNSW index.
4. **Query.** Sign-in, permission filter, rewrite, hybrid search, rerank, prompt, streamed answer with citations.
5. **Quality.** A test set that runs on every change, plus user feedback.
6. **Operations.** Trace every stage, and watch waiting time, cost and "not found" answers.
7. **Failure.** If the model is down, show the search results. *This app does that.*

How this project would change: SQLite and exact search become a database with an approximate index, uploads move to background workers, and every search gets a permission filter.

## Be honest about the limits

Interviewers like candidates who know where their project stops. This one has a single user, no sign-in, exact search, and a small test set. Say what you'd do next and why.
