"""LESSON 7 - SPREADSHEETS.   Code: rag/tables.py

Where plain RAG fails. Search returns a few chunks, but a total needs EVERY row.
So the model writes SQL and the database calculates. (Part 2 below needs an AI model.)

TRY IT
  1. Ask for an average, a top 3 and a month with no sales.
  2. Look at the SQL each time. Is it right? When is it wrong?
  3. Try to make run_sql() delete something. Which line stops you?

CHECK YOURSELF: why must SQL written by a model be read-only?
"""
import sys

from _setup import load_samples, title

from rag import pipeline, search, store, tables

documents = load_samples()
question = " ".join(sys.argv[1:]) or "What are the total sales in the South region?"

title("Plain RAG: does search return every row that the total needs?")
hits = search.search(question, documents)
sales = next(s for s in store.get_sheets(documents) if s["name"] == "sales_2026.csv")
rows = tables.load(sales["table_name"])
everything = "\n".join(h.text for h in hits)
found = sum(str(order) in everything for order in rows["order_id"])
print(f"The file has {len(rows)} rows. The chunks that search found contain {found} of them.")

title("The correct total, with SQL we wrote ourselves")
sql = f'SELECT region, SUM(amount_inr) AS total FROM "{sales["table_name"]}" GROUP BY region'
print(tables.run_sql(sql, {sales["table_name"]}).to_string(index=False))

title("SQL written by the model")
result = pipeline.retrieve(question, [], documents)
print(result.sql or result.error or "The model decided that no SQL is needed.")
if result.sql_result is not None:
    print(result.sql_result.to_string(index=False))
