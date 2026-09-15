r"""Bridge between Checkpoint 3.1 (measurement) and Checkpoint 4.1 (advanced retrieval).

WHY THIS FILE EXISTS
--------------------
Checkpoint 4.1 as written never scores anything — it only prints which documents
each strategy retrieves. Checkpoint 3.1 scores answers (pass/fail via an LLM judge)
but only knows single-pass retrieval. This file puts them together: it runs 3.1's
judge over 4.1's THREE retrievers (baseline / multi-step / graph) at a MATCHED
document count, and prints a pass rate for each. That is Checkpoint 4.1, step 5.

It evaluates two kinds of question:
  - single-paper factual questions (copied from 3.1) — advanced retrieval usually
    does NOT help here, because single-pass already finds the one right paper;
  - cross-document questions — where graph / multi-step are expected to help.

Run it with your OpenRouter key in .env, exactly like the other checkpoints.
"""

import json
import os
import re
from typing import Any, Callable

import networkx as nx
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = "openai/gpt-4o-mini"      # match 3.1's judge model
TEMPERATURE = 0.0
MATCHED_K = 3                          # same document budget for every strategy


# ---------------------------------------------------------------------------
# Corpus: enriched text (so factual questions CAN be answered) + authors/topics
# (so the graph has same_author / shares_topic edges). Same 4 papers throughout.
# ---------------------------------------------------------------------------
SAMPLE_DOCS = [
    {"id": "cav2011",
     "text": "CAV 2011 — the 23rd International Conference on Computer Aided "
             "Verification, held at the Snowbird resort near Salt Lake City, Utah, "
             "USA, July 14-20, 2011, edited by Ganesh Gopalakrishnan and Shaz Qadeer. "
             "It received 161 submissions and accepted 35 regular papers and 20 tool "
             "papers. Topics: model checking, SAT/SMT, program analysis.",
     "authors": ["Ganesh Gopalakrishnan", "Shaz Qadeer",
                 "Vijay Ganesh", "Armando Solar-Lezama"],
     "topics": ["formal verification", "model checking", "program analysis", "SAT solving"],
     "cites": []},

    {"id": "nye2019",
     "text": "Learning to Infer Program Sketches (Nye, Hewitt, Tenenbaum, "
             "Solar-Lezama; ICML 2019) introduces SKETCHADAPT, a neuro-symbolic "
             "program synthesis system. It learns an intermediate sketch — a DSL "
             "program tree with subtrees replaced by a <HOLE> token — pairing a neural "
             "seq-to-seq generator with a symbolic enumerative synthesizer guided by a "
             "learned recognizer. The division of labor between neural and symbolic "
             "parts is learned, not fixed (contrast Murali et al. 2017). It reaches "
             "about 90.0% AlgoLisp test accuracy.",
     "authors": ["Maxwell Nye", "Luke Hewitt", "Joshua Tenenbaum", "Armando Solar-Lezama"],
     "topics": ["program synthesis", "neuro-symbolic", "program sketches", "machine learning"],
     "cites": []},

    {"id": "flow2026",
     "text": "Reduced-Order Modeling of Parameterized Visco-Plastic Shallow Flows "
             "(Mizan, Timofeyev, Olshanskii) proposes a non-intrusive tensorial "
             "reduced-order model (TROM) for Herschel-Bulkley dam-break flows using "
             "truncated higher-order SVD (HOSVD). Varied parameters: yield stress "
             "tau_c in [0, 6000] Pa, depths h_L, h_R, and slope theta, on a 1100-point "
             "grid. Reported online speedup is roughly 87x to 104x.",
     "authors": ["Md Rezwan Bin Mizan", "Ilya Timofeyev", "Maxim Olshanskii"],
     "topics": ["reduced-order modeling", "tensor decomposition", "fluid dynamics", "HOSVD"],
     "cites": []},

    {"id": "lynx2012",
     "text": "Lynx: A Programmatic SAT Solver for the RNA-Folding Problem (Ganesh, "
             "O'Donnell, Soos, Devadas, Rinard, Solar-Lezama; SAT 2012). Lynx is an "
             "incremental 'programmatic' SAT solver that extends the CDCL solver "
             "CryptoMiniSat with a callback API, letting users insert domain-specific "
             "code into the solver's inner loop. It built the first SAT-based tool for "
             "RNA secondary structure prediction, achieving up to 30x less memory and "
             "up to 100x less time versus standard SAT approaches.",
     "authors": ["Vijay Ganesh", "Charles W. O'Donnell", "Mate Soos",
                 "Srinivas Devadas", "Martin C. Rinard", "Armando Solar-Lezama"],
     "topics": ["SAT solving", "program synthesis", "computational biology", "RNA folding"],
     "cites": []},
]
DOC_BY_ID = {d["id"]: d for d in SAMPLE_DOCS}


# ---------------------------------------------------------------------------
# LLM plumbing + system prompts (judge is copied from 3.1)
# ---------------------------------------------------------------------------
def make_llm() -> ChatOpenAI:
    load_dotenv()
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not set. Put it in a .env file and rerun.")
    return ChatOpenAI(model=LLM_MODEL, temperature=TEMPERATURE,
                      api_key=key, base_url=OPENROUTER_BASE_URL)

ANSWER_SYSTEM = (
    "You are a helpful assistant. Answer the question using ONLY the provided "
    "documents, and quote from them where you can. If the documents do not contain "
    "the answer, say so rather than guessing."
)
DECOMPOSE_SYSTEM = (
    "You are a query decomposition assistant. Break the user's question into 2-4 "
    "focused sub-queries covering everything needed to answer it. Return ONLY a JSON "
    'array of strings, e.g., ["sub-query 1", "sub-query 2"].'
)
JUDGE_SYSTEM = (
    "You are a strict evaluator. You are given an ANSWER and GRADING NOTES describing "
    "what a correct answer must contain. Reply with exactly one word: 'pass' if the "
    "answer satisfies the grading notes, or 'fail' if it does not."
)


# ---------------------------------------------------------------------------
# Retrieval — the three strategies from 4.1, all built on the same keyword base
# ---------------------------------------------------------------------------
def keyword_score(query: str, text: str) -> float:
    q = set(re.findall(r"[a-z0-9]+", query.lower()))
    t = set(re.findall(r"[a-z0-9]+", text.lower()))
    return float(len(q & t))


def baseline_retrieve(query: str, k: int) -> list[str]:
    scored = [(d["id"], keyword_score(query, d["text"])) for d in SAMPLE_DOCS]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [i for i, s in scored[:k] if s > 0]


def decompose_query(llm: ChatOpenAI, query: str) -> list[str]:
    raw = llm.invoke([SystemMessage(content=DECOMPOSE_SYSTEM),
                      HumanMessage(content=query)]).content.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("["): raw.rfind("]") + 1] if "[" in raw else raw
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list) and parsed and all(isinstance(x, str) for x in parsed):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass
    return [query]


def multistep_retrieve(llm: ChatOpenAI, query: str, k: int) -> list[str]:
    score_map: dict[str, float] = {}
    for sq in decompose_query(llm, query):
        for i, doc_id in enumerate(baseline_retrieve(sq, 3 * k)):
            score_map[doc_id] = score_map.get(doc_id, 0.0) + (3 * k - i)
    ranked = sorted(score_map.items(), key=lambda kv: kv[1], reverse=True)
    return [doc_id for doc_id, _ in ranked[:k]]


def build_graph(docs: list[dict]) -> nx.DiGraph:
    G = nx.DiGraph()
    for d in docs:
        G.add_node(f"doc:{d['id']}", node_type="paper")
        for cited in d.get("cites", []):
            G.add_edge(f"doc:{d['id']}", f"doc:{cited}", edge_type="cites")
        for a in d.get("authors", []):
            G.add_node(f"author:{a}", node_type="author")
            G.add_edge(f"doc:{d['id']}", f"author:{a}", edge_type="by_author")
        for t in d.get("topics", []):
            G.add_node(f"topic:{t}", node_type="topic")
            G.add_edge(f"doc:{d['id']}", f"topic:{t}", edge_type="on_topic")
    return G


def graph_retrieve(graph: nx.DiGraph, query: str, k: int) -> list[str]:
    """Seed with keyword hits, then add neighbors — but truncate to k so the
    comparison uses the SAME document budget as baseline (fair matched count)."""
    order: list[str] = list(baseline_retrieve(query, k))
    seeds = set(order)
    for seed in list(seeds):
        node = f"doc:{seed}"
        if not graph.has_node(node):
            continue
        for _, target, ed in graph.out_edges(node, data=True):
            et = ed.get("edge_type")
            if et == "cites":
                sib = target.removeprefix("doc:")
                if sib not in order:
                    order.append(sib)
            elif et in ("by_author", "on_topic"):
                for s, _, ed2 in graph.in_edges(target, data=True):
                    if ed2.get("edge_type") == et:
                        sib = s.removeprefix("doc:")
                        if sib not in order:
                            order.append(sib)
    return order[:k]


# ---------------------------------------------------------------------------
# Answer + judge
# ---------------------------------------------------------------------------
def answer_from_docs(llm: ChatOpenAI, query: str, doc_ids: list[str]) -> str:
    if not doc_ids:
        return "(no documents retrieved)"
    context = "\n\n".join(f"[{i}] {DOC_BY_ID[i]['text']}" for i in doc_ids if i in DOC_BY_ID)
    return llm.invoke([SystemMessage(content=ANSWER_SYSTEM),
                       HumanMessage(content=f"Documents:\n{context}\n\nQuestion: {query}")]).content


def judge(llm: ChatOpenAI, answer_text: str, grading_notes: str) -> str:
    verdict = llm.invoke([SystemMessage(content=JUDGE_SYSTEM),
                          HumanMessage(content=f"ANSWER:\n{answer_text}\n\nGRADING NOTES:\n{grading_notes}\n\nVerdict (pass/fail):")]).content.strip().lower()
    return "pass" if "pass" in verdict else "fail"


# ---------------------------------------------------------------------------
# Evaluation set: single-paper factual (from 3.1) + cross-document (new)
# ---------------------------------------------------------------------------
EVAL_SET = [
    {"kind": "single-paper",
     "question": "What edition and venue was CAV 2011, and how many submissions and "
                 "regular papers did it have?",
     "grading_notes": "Must give 23rd edition, Snowbird/Utah, and the 161 submissions "
                      "/ 35 regular papers figures."},
    {"kind": "single-paper",
     "question": "In 'Learning to Infer Program Sketches', what is the <HOLE> sketch "
                 "and how is the neural/symbolic division of labor set?",
     "grading_notes": "Must say the sketch has <HOLE> subtrees and that the division "
                      "of labor is LEARNED, not fixed."},
    {"kind": "single-paper",
     "question": "What solver does Lynx extend and what memory/time gains did it report?",
     "grading_notes": "Must say it extends CryptoMiniSat and reports up to 30x less "
                      "memory / up to 100x less time."},
    {"kind": "single-paper",
     "question": "What method does the visco-plastic shallow-flow paper propose and "
                 "what speedup is reported?",
     "grading_notes": "Must say non-intrusive HOSVD/Tucker TROM and a speedup around "
                      "87x-104x."},
    # --- cross-document: these need MORE THAN ONE paper, where advanced helps ---
    {"kind": "cross-document",
     "question": "Which papers in this corpus involve Armando Solar-Lezama, and how "
                 "does his work span neural program sketches and SAT solving?",
     "grading_notes": "Must reference BOTH the SKETCHADAPT/program-sketches work AND "
                      "the Lynx programmatic SAT solver as Solar-Lezama papers. Naming "
                      "only one is a fail."},
    {"kind": "cross-document",
     "question": "Compare a neural sketch-generation approach to program synthesis "
                 "with a programmatic SAT-solving approach.",
     "grading_notes": "Must contrast the neuro-symbolic sketch generator (SKETCHADAPT) "
                      "with the callback-based programmatic SAT solver (Lynx). Needs "
                      "both papers; discussing only one is a fail."},
]


def evaluate(llm: ChatOpenAI, name: str,
             retrieve: Callable[[str, int], list[str]], k: int) -> dict[str, Any]:
    print("\n" + "#" * 72 + f"\n# STRATEGY: {name}  (matched k={k})\n" + "#" * 72)
    passes = 0
    per_kind: dict[str, list[int]] = {"single-paper": [0, 0], "cross-document": [0, 0]}
    for i, item in enumerate(EVAL_SET, 1):
        ids = retrieve(item["question"], k)
        ans = answer_from_docs(llm, item["question"], ids)
        verdict = judge(llm, ans, item["grading_notes"])
        ok = verdict == "pass"
        passes += ok
        per_kind[item["kind"]][0] += ok
        per_kind[item["kind"]][1] += 1
        print(f"Q{i} [{item['kind']}] retrieved={ids} -> {verdict.upper()}")
    print(f"  -> {name} pass rate: {passes}/{len(EVAL_SET)}  "
          f"(single-paper {per_kind['single-paper'][0]}/{per_kind['single-paper'][1]}, "
          f"cross-document {per_kind['cross-document'][0]}/{per_kind['cross-document'][1]})")
    return {"name": name, "passes": passes, "total": len(EVAL_SET), "per_kind": per_kind}


def main() -> None:
    llm = make_llm()
    graph = build_graph(SAMPLE_DOCS)

    results = [
        evaluate(llm, "BASELINE (single-pass)",
                 lambda q, k: baseline_retrieve(q, k), MATCHED_K),
        evaluate(llm, "MULTI-STEP (decomposition)",
                 lambda q, k: multistep_retrieve(llm, q, k), MATCHED_K),
        evaluate(llm, "GRAPH (author/topic neighbors)",
                 lambda q, k: graph_retrieve(graph, q, k), MATCHED_K),
    ]

    print("\n" + "=" * 72 + "\nSUMMARY — pass rate at matched document count\n" + "=" * 72)
    for r in results:
        sp = r["per_kind"]["single-paper"]
        cd = r["per_kind"]["cross-document"]
        print(f"  {r['name']:<32} total {r['passes']}/{r['total']}   "
              f"single-paper {sp[0]}/{sp[1]}   cross-document {cd[0]}/{cd[1]}")
    print("\nExpectation: single-paper rows are similar across strategies (single-pass "
          "already finds the one right paper); improvement, if any, shows in the "
          "cross-document column, where graph/multi-step add the related paper.")


if __name__ == "__main__":
    main()
