r"""Capstone Checkpoint 4.1 — Advanced Retrieval Implementation (adapted).
Jupytext-style cell markers (# %% / # %% [markdown]) — runnable as a
plain script AND openable as cells in VS Code/PyCharm/Jupytext.

Adapted to a 4-document sample corpus built from real uploaded PDFs, with a
graph that treats papers, authors, and topics as first-class nodes and edges
for cites / same_author / shares_topic.
"""

# %% [markdown]
# # Capstone Checkpoint 4.1 — Advanced Retrieval Implementation
# **MO-LLM Module 4/Required Capstone Checkpoint (120 minutes)**
#
# ## What this checkpoint is
#
# This checkpoint advances your capstone system from a *single-pass* retriever to an
# **advanced retriever**. You will use the baseline retrieval system you built in
# Checkpoint 2.1 and evaluated in Checkpoint 3.1 to identify where single-pass retrieval
# falls short and apply the Module 4 techniques to fix it:
#
# - **Lab 4.1 — multistep retrieval (query decomposition):** Rewrite a complex
#   question into focused sub-queries, retrieve for each, and merge the results.
# - **Lab 4.2 — graph-based retrieval:** Organize your corpus as a graph of
#   relationships (citations, shared topics, links, same author/entity) and pull in
#   *related* documents a keyword/vector search would miss.
#
# You then **measure the improvement** against your 3.1 baseline. The graded
# deliverable is a **500-750 word written report** (final section). This script is a
# runnable demonstration of both techniques on a tiny sample corpus so you can see
# them work before adapting them to your real system.

# %% [markdown]
# ## Step 1 — Keep your capstone scenario
#
# Scenario: **Research Paper Navigator**. Natural relationships to exploit in a graph:
# citations, shared authors, shared topics/keywords.

# %% [markdown]
# ## Setup (~5 min)
#
# 1. **Python 3.11 or 3.12**
# 2. `pip install langchain-openai langchain-core python-dotenv networkx`
# 3. Use the OpenRouter API key provided for this course (`openai/gpt-5.4-mini`).
# 4. Create a `.env` file next to this script: `OPENROUTER_API_KEY=sk-or-v1-...`

# %%
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

# %%
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = "openai/gpt-5.4-mini"  # Latest small OpenAI model, fast; covered by course credits
TEMPERATURE = 0.2
LOG_PATH = Path.cwd() / "checkpoint_4_1_responses.log"

# === SET THIS to the scenario you chose in Checkpoint 1.1 ===
SCENARIO = "research_papers"   # "research_papers" or "wikipedia"

DECOMPOSE_SYSTEM = (
    "You are a query decomposition assistant for a document retrieval system. "
    "Break the user's question into 2-4 focused sub-queries that together cover "
    "everything needed to answer it. Each sub-query should target a distinct aspect. "
    'Return ONLY a JSON array of strings, e.g., ["sub-query 1", "sub-query 2"].'
)

ANSWER_SYSTEM = (
    "You are a helpful assistant. Answer the question using only the provided "
    "documents. PRIMARY documents were directly retrieved for the question; CONTEXT "
    "documents were pulled in as related material and should be used only for support. "
    "Quote from the documents where you can. If they do not contain the answer, say so "
    "rather than guessing."
)


# %%
def check_api_key() -> str:
    load_dotenv()
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY not set. Grab a key at https://openrouter.ai/keys, "
            "put it in a .env file next to this script, and rerun."
        )
    return key


def make_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=TEMPERATURE,
        api_key=check_api_key(),
        base_url=OPENROUTER_BASE_URL,
    )


def log_response(label: str, prompt: str, response: str) -> None:
    ts = datetime.now().isoformat(timespec="seconds")
    entry = (
        f"[{ts}]  {label}  SCENARIO={SCENARIO}  MODEL={LLM_MODEL}\n"
        f"PROMPT:   {prompt}\n"
        f"RESPONSE: {response}\n"
        f"{'-' * 72}\n"
    )
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(entry)


# %% [markdown]
# ## A tiny sample corpus (built from real uploaded PDFs)
#
# Four "documents" derived from actual papers, each with `id`, `text`, `authors`,
# `topics`, and `cites`. In the real system these fields would be extracted from the
# PDFs (author block + reference-section matching). Relationships verified from the
# PDFs themselves:
#
# - **Armando Solar-Lezama** co-authors `nye2019` and `lynx2012`, and has a paper in
#   the `cav2011` volume  ->  shared-author edges link all three CS documents.
# - **Vijay Ganesh** authored `lynx2012` and gave the HAMPI tutorial in `cav2011`.
# - `flow2026` (the mis-named file) shares no author, topic, or citation with the
#   others, so it is intentionally isolated — a good test that graph retrieval does
#   NOT drag in unrelated documents.
# - No intra-corpus **citations** were found among these four PDFs, so `cites` is empty
#   everywhere. The graph's recall gain here therefore comes from author/topic edges.
#   (Your real ~150-paper corpus will have genuine citation edges; the schema supports
#   them.)

# %%
SAMPLE_DOCS = [
    {"id": "cav2011",  # DBLP_conf_cav_2011.pdf (proceedings front-matter, not a single paper)
     "text": "CAV 2011 proceedings (Computer Aided Verification, 23rd Intl. Conf.): "
             "theory and practice of computer-aided verification and analysis for "
             "hardware and software; model checking, SAT/SMT, program analysis.",
     # editors + contributors present in the volume that create genuine cross-links:
     # Ganesh gave the HAMPI tutorial; Solar-Lezama co-authored a paper in the TOC.
     "authors": ["Ganesh Gopalakrishnan", "Shaz Qadeer",
                 "Vijay Ganesh", "Armando Solar-Lezama"],
     "topics": ["formal verification", "model checking", "program analysis", "SAT solving"],
     "cites": []},

    {"id": "nye2019",  # DBLP_conf_icml_NyeHTS19.pdf
     "text": "Learning to Infer Program Sketches (Nye, Hewitt, Tenenbaum, "
             "Solar-Lezama): a neuro-symbolic system that learns an intermediate "
             "sketch representation between a neural generator and a symbolic synthesizer.",
     "authors": ["Maxwell Nye", "Luke Hewitt", "Joshua Tenenbaum", "Armando Solar-Lezama"],
     "topics": ["program synthesis", "neuro-symbolic", "program sketches", "machine learning"],
     "cites": []},

    {"id": "flow2026",  # DBLP_conf_pldi_ChaudhuriS10.pdf  <-- WRONG FILE: the contents are a
                        # visco-plastic flow ROM paper, NOT Chaudhuri & Solar-Lezama (PLDI'10).
     "text": "Reduced-Order Modeling of Parameterized Visco-Plastic Shallow Flows "
             "(Mizan, Timofeyev, Olshanskii): non-intrusive tensor ROM (HOSVD) for "
             "Herschel-Bulkley dam-break flows.",
     "authors": ["Md Rezwan Bin Mizan", "Ilya Timofeyev", "Maxim Olshanskii"],
     "topics": ["reduced-order modeling", "tensor decomposition", "fluid dynamics", "HOSVD"],
     "cites": []},  # deliberately isolated: no shared author/topic/citation with the others

    {"id": "lynx2012",  # DBLP_conf_sat_GaneshOSDRS12.pdf
     "text": "Lynx: A Programmatic SAT Solver for the RNA-Folding Problem (Ganesh, "
             "O'Donnell, Soos, Devadas, Rinard, Solar-Lezama): a callback API lets "
             "users inject domain-specific clause-generation into a CDCL SAT solver.",
     "authors": ["Vijay Ganesh", "Charles W. O'Donnell", "Mate Soos",
                 "Srinivas Devadas", "Martin C. Rinard", "Armando Solar-Lezama"],
     "topics": ["SAT solving", "program synthesis", "computational biology", "RNA folding"],
     "cites": []},
]
DOC_BY_ID = {d["id"]: d for d in SAMPLE_DOCS}


def keyword_score(query: str, text: str) -> float:
    """A tiny, dependency-free relevance score: shared word count. Stands in for your
    real hybrid retriever, so the retrieval step needs no extra dependencies. The demo
    still calls the LLM, which requires an OpenRouter API key."""
    q = set(re.findall(r"[a-z0-9]+", query.lower()))
    t = set(re.findall(r"[a-z0-9]+", text.lower()))
    return float(len(q & t))


def baseline_retrieve(query: str, k: int = 3) -> list[tuple[str, float]]:
    """Single-pass retrieval: score every doc once by its TEXT only, take the top k.

    Note: this scores only the document text, NOT the authors/topics metadata — which
    is exactly why keyword search can miss a relationally-central paper (see the demo).
    """
    scored = [(d["id"], keyword_score(query, d["text"])) for d in SAMPLE_DOCS]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [(i, s) for i, s in scored[:k] if s > 0]


# %% [markdown]
# ## Step 2 — Multistep retrieval (provided, adapted from Lab 4.1)
#
# `decompose_query` asks the LLM to split the question into sub-queries. For each
# sub-query, we retrieve the top documents and **sum** each document's score across
# the sub-queries. A document relevant to several parts of the question rises to the
# top. (In your real system, replace `baseline_retrieve` with your 2.1 retriever.)

# %%
def decompose_query(llm: ChatOpenAI, query: str) -> list[str]:
    messages = [SystemMessage(content=DECOMPOSE_SYSTEM), HumanMessage(content=query)]
    raw = llm.invoke(messages).content.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("["): raw.rfind("]") + 1] if "[" in raw else raw
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed) and parsed:
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass
    return [query]


def multistep_retrieve(llm: ChatOpenAI, query: str, k: int = 3) -> list[str]:
    sub_queries = decompose_query(llm, query)
    print(f"  decomposed into: {sub_queries}")
    score_map: dict[str, float] = {}
    for sq in sub_queries:
        for doc_id, score in baseline_retrieve(sq, 3 * k):
            score_map[doc_id] = score_map.get(doc_id, 0.0) + score
    ranked = sorted(score_map.items(), key=lambda kv: kv[1], reverse=True)
    return [doc_id for doc_id, _ in ranked[:k]]


# %% [markdown]
# ## Step 3 — Graph-based retrieval (adapted from Lab 4.2)
#
# The graph now has **three node types** — `paper`, `author`, `topic` — matching the
# schema in `my_advanced_plan()`. Edges:
#
# - `cites`     : paper -> paper (real citations; empty for this sample corpus)
# - `by_author` : paper -> author   (surfaces the **same_author** relation between papers)
# - `on_topic`  : paper -> topic    (surfaces the **shares_topic** relation between papers)
#
# Retrieval seeds with the baseline hits, then pulls in: cited papers, papers by a
# shared author, and papers on a shared topic — deduplicated, with a source label.

# %%
def build_graph(docs: list[dict]) -> nx.DiGraph:
    G = nx.DiGraph()
    for d in docs:
        G.add_node(f"doc:{d['id']}", node_type="paper")
        for cited in d.get("cites", []):
            G.add_edge(f"doc:{d['id']}", f"doc:{cited}", edge_type="cites")
        for author in d.get("authors", []):
            a = f"author:{author}"
            G.add_node(a, node_type="author")
            G.add_edge(f"doc:{d['id']}", a, edge_type="by_author")
        for topic in d.get("topics", []):
            t = f"topic:{topic}"
            G.add_node(t, node_type="topic")
            G.add_edge(f"doc:{d['id']}", t, edge_type="on_topic")
    return G


def graph_retrieve(graph: nx.DiGraph, query: str, k: int = 3) -> dict[str, str]:
    """Return {doc_id: source_label}: baseline seeds plus their graph neighbors.

    Labels: 'seed' (baseline hit / PRIMARY), 'cited', 'same_author', 'shares_topic'.
    """
    union: dict[str, str] = {}
    for doc_id, _ in baseline_retrieve(query, k):
        union[doc_id] = "seed"

    for seed in list(union):
        node = f"doc:{seed}"
        if not graph.has_node(node):
            continue
        for _, target, ed in graph.out_edges(node, data=True):
            etype = ed.get("edge_type")
            if etype == "cites":
                if target.removeprefix("doc:") not in union:
                    union[target.removeprefix("doc:")] = "cited"
            elif etype in ("by_author", "on_topic"):
                label = "same_author" if etype == "by_author" else "shares_topic"
                # sibling papers connected to the same author/topic node
                for sib, _, ed2 in graph.in_edges(target, data=True):
                    if ed2.get("edge_type") == etype:
                        sib_id = sib.removeprefix("doc:")
                        if sib_id not in union:           # never overwrite a seed
                            union[sib_id] = label
    return union


# %% [markdown]
# ## Step 4 — Your advanced-retrieval plan
#
# The plan describes the schema you implement in the real system and discuss in the
# report. Here `node_types`/`edge_types` use report-friendly names:
# `paper` = the `doc:` nodes; `same_author`/`shares_topic` are the paper-to-paper
# relations surfaced by the `by_author`/`on_topic` edges above.

# %%
def my_advanced_plan() -> dict[str, Any]:
    return {
        "technique": "both",
        "node_types": ["paper", "author", "topic"],
        "edge_types": ["cites", "same_author", "shares_topic"],
        "test_queries": [
            "How has Armando Solar-Lezama's program synthesis work developed "
            "across sketching, neuro-symbolic learning, and programmatic SAT solving?",
            "Compare SAT/symbolic approaches to program synthesis with neural "
            "sketch-generation approaches.",
            "Which verification or synthesis papers share authors across different "
            "venues (CAV, ICML, SAT)?",
        ],
        "rationale": (
            "The corpus has explicit shared-author edges (Solar-Lezama links the "
            "sketches and Lynx papers) and shared-topic edges around program synthesis, "
            "so a graph surfaces related work that keyword search misses; the "
            "evolution/comparison queries are multi-faceted, which decomposition handles."
        ),
    }


# %% [markdown]
# ## Step 5 — Run baseline vs. advanced and capture the evidence
#
# The demo query is chosen so that **keyword search misses a relationally-central
# paper**: `lynx2012` scores 0 on the query text (its abstract says "Programmatic" and
# "SAT solver", not "program synthesis"), yet it is by the same author (Solar-Lezama)
# and on the same topic (program synthesis) as the top hit. Graph retrieval recovers
# it; the isolated `flow2026` is correctly left out.

# %%
def answer_from_docs(llm: ChatOpenAI, query: str, docs) -> str:
    """docs may be a list[str] (all treated as PRIMARY) or a dict[str, str] mapping
    doc_id -> source_label from graph_retrieve (seed -> PRIMARY, else CONTEXT)."""
    items = docs.items() if isinstance(docs, dict) else [(d, "seed") for d in docs]
    lines = []
    for doc_id, source in items:
        if doc_id not in DOC_BY_ID:
            continue
        tag = "PRIMARY" if source == "seed" else f"CONTEXT/{source}"
        lines.append(f"[{tag} | {doc_id}] {DOC_BY_ID[doc_id]['text']}")
    context = "\n\n".join(lines)
    messages = [
        SystemMessage(content=ANSWER_SYSTEM),
        HumanMessage(content=f"Documents:\n{context}\n\nQuestion: {query}"),
    ]
    return llm.invoke(messages).content


def run_one_query(llm: ChatOpenAI, graph: nx.DiGraph, query: str) -> None:
    """Run baseline / multi-step / graph retrieval for a single query and print
    the comparison plus the graph-augmented answer."""
    print("=" * 72)
    print(f"Query: {query}\n")

    base = [i for i, _ in baseline_retrieve(query, 3)]
    print(f"BASELINE (single-pass) retrieved: {base}")

    multi = multistep_retrieve(llm, query, 3)
    print(f"MULTI-STEP retrieved:             {multi}")

    g = graph_retrieve(graph, query, 3)
    print(f"GRAPH retrieved (with sources):   {g}")

    recovered = [d for d in g if d not in base]
    print(f"  -> graph added (missed by keyword search): {recovered}")

    answer = answer_from_docs(llm, query, g)   # pass the dict so PRIMARY/CONTEXT are labeled
    print(f"\nGraph-augmented answer:\n{answer}\n")
    log_response("GRAPH", query, answer)


def run_demo() -> None:
    llm = make_llm()
    graph = build_graph(SAMPLE_DOCS)
    plan = my_advanced_plan()

    print(f"Checkpoint 4.1 demo — scenario: {SCENARIO}")
    print(f"Running the {len(plan['test_queries'])} test_queries from my_advanced_plan().\n")

    # The demo now runs the SAME questions listed in the plan, instead of a
    # separate hardcoded query, so the demo and the report describe the same test set.
    for query in plan["test_queries"]:
        run_one_query(llm, graph, query)

    print("=" * 72)
    print("Your advanced-retrieval plan:")
    print(json.dumps(plan, indent=2))

    print("=" * 72)
    print("Done. Now reproduce this comparison in YOUR real system (baseline vs "
          "advanced, matched document count) and use the numbers in your report.")


run_demo()

# %% [markdown]
# ## Step 6
#
# The checkpoint deliverable is your completed Capstone Checkpoint 4.1 worksheet, not
# code. Using evidence from your real system, cover:
#
# 1. **System overview** — scenario and your 2.1 baseline retriever.
# 2. **Failure diagnosis** — the retrieval failure found via 3.1, and why it occurs.
# 3. **Data redesign** — the node/edge schema (paper/author/topic; cites/same_author/
#    shares_topic) and why you chose it. Note honestly that citations were sparse in
#    your sample, so author/topic edges carried the recall gain.
# 4. **Advanced retrieval implemented** — decomposition and/or graph traversal, with
#    code or log evidence. PRIMARY vs CONTEXT documents are labeled in the prompt.
# 5. **Comparative evaluation** — re-run 3.1 on baseline vs advanced, **comparing a
#    similar number of retrieved documents**, and report before/after.
# 6. **Analysis & reflection** — where it helped (recovered same-author/same-topic
#    papers keyword search missed), where it hurt (redundant/over-broad context), the
#    cost/latency trade-off, and remaining limitations (e.g. keyword brittleness,
#    metadata-extraction errors).