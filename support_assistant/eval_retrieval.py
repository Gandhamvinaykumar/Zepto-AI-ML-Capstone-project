"""Retrieval and routing evaluation for the Zepto support assistant.

Place this file in support_assistant/ and run from that folder:
    python eval_retrieval.py

It reports:
  1. Routing accuracy (retrieval-distance router, threshold RELEVANCE_MAX_DISTANCE)
  2. Retrieval hit@1, hit@3 and MRR (router bypassed, so retrieval is measured alone)
  3. End-to-end answer rate (router + retrieval, as the API would behave)
and writes eval_results.csv with one row per test question.
"""
import csv
from pathlib import Path

from main import RELEVANCE_MAX_DISTANCE, assistant  # builds the ChromaDB collection on import

# (query, accepted source docs, expected intent)
POLICY_SET = [
    ("What is the delivery fee for orders below INR 149?", {"doc_01.txt"}),
    ("How much extra does priority delivery cost?", {"doc_01.txt"}),
    ("Do you deliver outside the serviceable pin codes?", {"doc_01.txt"}),
    ("How long do refunds take to reach my bank account?", {"doc_02.txt"}),
    ("Can I return an opened shampoo bottle?", {"doc_02.txt"}),
    ("How many days do I have to return packaged snacks?", {"doc_02.txt"}),
    ("What does Zepto Pass+ cost per month?", {"doc_03.txt"}),
    ("Will I get my money back if I cancel my membership mid-month?", {"doc_03.txt"}),
    ("Where can I see live tracking of my order?", {"doc_04.txt"}),
    ("My order has not moved for 25 minutes past the estimate. What should I do?", {"doc_04.txt"}),
    ("Can I cancel my order after it is packed?", {"doc_05.txt"}),
    ("What happens if the rider is unavailable for my packed order?", {"doc_05.txt"}),
    ("I received a damaged item. How do I report it?", {"doc_06.txt", "doc_02.txt"}),
    ("Do I need a photo for a refund on a 1500 INR order?", {"doc_06.txt"}),
    ("What denominations do gift cards come in?", {"doc_07.txt"}),
    ("Can I use two gift cards in one purchase?", {"doc_07.txt"}),
    ("Is there phone support?", {"doc_08.txt"}),
    ("What are the support hours?", {"doc_08.txt"}),
]
OUT_OF_SCOPE = [
    "What is the capital of France?",
    "Write me a poem about tomatoes.",
    "Who won the cricket world cup?",
]

rows = []
in_dists, out_dists = [], []
hit1 = hit3 = 0
rr_total = 0.0
routed_ok = 0
answered = 0

for query, accepted in POLICY_SET:
    chunks = assistant.retrieve_chunks(query, top_k=3)
    ids = [c["id"] for c in chunks]
    rank = next((i + 1 for i, d in enumerate(ids) if d in accepted), None)
    h1, h3 = rank == 1, rank is not None
    hit1 += h1
    hit3 += h3
    rr_total += (1 / rank) if rank else 0.0
    intent, best, _ = assistant.route(query)
    in_dists.append(best)
    ok_route = intent == "policy_question"
    routed_ok += ok_route
    answered += ok_route and h3
    rows.append([query, "policy", ";".join(sorted(accepted)), ";".join(ids), rank or "miss", intent, round(best, 3)])

for query in OUT_OF_SCOPE:
    intent, best, _ = assistant.route(query)
    out_dists.append(best)
    ok_route = intent == "general_question"
    routed_ok += ok_route
    rows.append([query, "out_of_scope", "", "", "n/a", intent, round(best, 3)])

n_policy = len(POLICY_SET)
n_total = n_policy + len(OUT_OF_SCOPE)
print(f"Policy questions: {n_policy}, out-of-scope: {len(OUT_OF_SCOPE)}")
print(f"Retrieval hit@1: {hit1}/{n_policy} ({hit1 / n_policy:.0%})")
print(f"Retrieval hit@3: {hit3}/{n_policy} ({hit3 / n_policy:.0%})")
print(f"MRR: {rr_total / n_policy:.3f}")
print(f"Routing accuracy: {routed_ok}/{n_total} ({routed_ok / n_total:.0%})")
print(f"End-to-end answered correctly (routed + hit@3): {answered}/{n_policy}")

print(f"\nThreshold in use: {RELEVANCE_MAX_DISTANCE}")
print(f"Best-match distance, policy questions:  min {min(in_dists):.3f}, max {max(in_dists):.3f}")
print(f"Best-match distance, out-of-scope:      min {min(out_dists):.3f}, max {max(out_dists):.3f}")
if max(in_dists) < min(out_dists):
    print(f"Clean separation. A threshold near {(max(in_dists) + min(out_dists)) / 2:.2f} splits them.")
else:
    print("Distances overlap: no single threshold separates every case (see failures below).")

print("\nFailure cases:")
for q, kind, accepted, ids, rank, intent, dist in rows:
    if kind == "policy" and (rank == "miss" or rank != 1 or intent != "policy_question"):
        print(f"- {q}\n    expected {accepted} | retrieved {ids} | rank {rank} | routed as {intent} | dist {dist}")
    if kind == "out_of_scope" and intent != "general_question":
        print(f"- {q} | wrongly routed as {intent} | dist {dist}")

out = Path(__file__).with_name("eval_results.csv")
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["query", "type", "expected_docs", "retrieved_top3", "rank", "routed_intent", "best_distance"])
    w.writerows(rows)
print(f"\nSaved {out.name}")
