r"""Capstone Checkpoint 3.1 — Evaluation Infrastructure and Baseline Diagnosis (starter).
Jupytext-style cell markers (# %% / # %% [markdown]) — runnable as a
plain script AND openable as cells in VS Code / PyCharm / Jupytext.

This demonstration system is not your capstone system and 
does not use the Research Paper Navigator or Wikipedia corpus.
"""

# %% [markdown]
# # Capstone Checkpoint 3.1 — Evaluation Infrastructure and Baseline Diagnosis
# **MO-LLM Module 3 / Required Capstone Checkpoint (120 minutes)**
#
# ## What this checkpoint is
#
# #
# This mirrors **Lab 3.1** (an LLM-judge that scores answers pass/fail against grading
# notes), applied to your capstone system. 
# You have a baseline retrieval system from Checkpoint 2.1. In this checkpoint, 
# you will use a structured evaluation approach to measure baseline performance, diagnose strengths 
# and weaknesses, and examine whether the evaluation framework detects problematic outputs.
# The starter script includes a small demonstration corpus and retriever to illustrate the 
# evaluation workflow. Apply the same evaluation approach to your selected capstone scenario and 
# baseline retrieval system. The graded deliverable is the completed Capstone Checkpoint 3.1 worksheet.
#
# **Learning outcomes (Module 3):**
# 1. Define evaluation metrics that reflect the real-world performance requirements of an LLM-powered retrieval system.
# 2. Identify key variables that influence system performance during evaluation and development.
# 3. Use language models to support evaluation tasks while avoiding common pitfalls.
# 4. Evaluate the performance of a retrieval-augmented system during development using a structured evaluation framework.

# %% [markdown]
# ## Step 1 — Keep your capstone scenario
#
# Use the **same scenario and baseline retriever** from Checkpoints 1.1 and 2.1.
#
# | Scenario | Corpus |
# |---|---|
# | **Research Paper Navigator** | ~150 research-paper PDFs (`Labs/CapstoneDatasets/ResearchPapers/`) |
# | **Wikipedia Retrieval Engine** | ~2,400 Wikipedia HTML articles (`Labs/CapstoneDatasets/Wikipedia/`) |

# %% [markdown]
# ## Setup (~5 min)
#
# 1. **Python 3.11 or 3.12.**
# 2. `pip install langchain-openai langchain-core python-dotenv`
# 3. Use the OpenRouter API key provided for this course.
# 4. Create a `.env` file next to this script: `OPENROUTER_API_KEY=sk-or-v1-...`
#
# Runs on a tiny built-in sample corpus, so you do not need to prepare your own dataset.
# It still requires an OpenRouter API key to run the LLM (it is not offline or free of API
# calls). You apply the same evaluation approach to your real system for the report.

# %%
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import os
import re
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

# %%
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = "openai/gpt-5.4-mini"  # latest small OpenAI model, fast; covered by course credits
TEMPERATURE = 0.2
TOP_K = 3
LOG_PATH = Path.cwd() / "checkpoint_3_1_evaluation.log"

SCENARIO = "research_papers"   # "research_papers" or "wikipedia"

ANSWER_SYSTEM = (
    "You are a helpful assistant. Answer the question using ONLY the provided "
    "documents, and quote from them where you can. If the documents do not contain "
    "the answer, say so rather than guessing."
)
JUDGE_SYSTEM = (
    "You are a strict evaluator. You are given an ANSWER and GRADING NOTES describing "
    "what a correct answer must contain. Reply with exactly one word: 'pass' if the "
    "answer satisfies the grading notes, or 'fail' if it does not."
)


# %%
def check_api_key() -> str:
    load_dotenv()
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Use the OpenRouter API key "
            "provided for this course, put it in a .env file next to this "
            "script, and rerun."
        )
    return key


def make_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=TEMPERATURE,
        api_key=check_api_key(),
        base_url=OPENROUTER_BASE_URL,
    )


def log(label: str, text: str) -> None:
    ts = datetime.now().isoformat(timespec="seconds")
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(f"[{ts}] {label}\n{text}\n{'-' * 72}\n")


# %% [markdown]
# ## Demonstration corpus + retriever (provided to illustrate the evaluation workflow)

# %%
SAMPLE_DOCS = [
    {"id": "doc1", "text": "Program synthesis: generating programs automatically from a specification, such as input-output examples or a logical formula."},
    {"id": "doc2", "text": "The sketching approach lets a programmer write a partial program with holes, and a synthesizer fills the holes to satisfy a specification."},
    {"id": "doc3", "text": "Retrieval-augmented generation grounds a language model's answers in documents retrieved from a corpus, reducing hallucination."},
    {"id": "doc4", "text": "BM25 is a keyword ranking function that scores documents by term frequency and inverse document frequency."},
    {"id": "doc5", "text": "Vector search embeds text into dense vectors and ranks documents by cosine similarity to the query embedding."},
    {"id": "doc6", "text": "Evaluation of retrieval systems measures whether the retrieved documents actually contain the information needed to answer the query."},
]
DOC_BY_ID = {d["id"]: d for d in SAMPLE_DOCS}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve(query: str, k: int = TOP_K) -> list[tuple[str, float]]:
    q = _tokens(query)
    scored = [(d["id"], float(len(q & _tokens(d["text"])))) for d in SAMPLE_DOCS]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [(doc_id, score) for doc_id, score in scored[:k] if score > 0]


def answer(llm: ChatOpenAI, query: str, doc_ids: list[str]) -> str:
    context = "\n\n".join(f"[{i}] {DOC_BY_ID[i]['text']}" for i in doc_ids if i in DOC_BY_ID)
    messages = [
        SystemMessage(content=ANSWER_SYSTEM),
        HumanMessage(content=f"Documents:\n{context}\n\nQuestion: {query}"),
    ]
    return llm.invoke(messages).content


# %% [markdown]
# ## Step 2 — The evaluation metric (provided)
#
# A simple **LLM-judge** that returns pass/fail by checking an answer against grading
# notes — the same idea as Lab 3.1's DiscreteMetric, written directly here so the
# checkpoint needs no extra packages. Tuning this metric (stricter notes, a 'partial'
# level, a stronger judge model) is part of the diagnosis.

# %%
def judge(llm: ChatOpenAI, answer_text: str, grading_notes: str) -> str:
    messages = [
        SystemMessage(content=JUDGE_SYSTEM),
        HumanMessage(content=f"ANSWER:\n{answer_text}\n\nGRADING NOTES:\n{grading_notes}\n\nVerdict (pass/fail):"),
    ]
    verdict = llm.invoke(messages).content.strip().lower()
    return "pass" if "pass" in verdict else "fail"


# %% [markdown]
# ## Step 3 — Your evaluation set (TODO)
#
# Define the test set your evaluation runs on. Each item is a question plus
# **grading notes** — a short description of what a correct answer must contain (the
# judge checks the answer against these). Good evaluation sets include questions you
# expect to pass AND questions that probe known weaknesses.
#
# Return a list of 3-5 dicts: `{"question": "...", "grading_notes": "..."}`.

# %%
def my_eval_set() -> list[dict]:
    """Return 3-5 evaluation items for the four-document scenario.

    Each ground-truth item has:
        id               - stable identifier
        question         - the question posed to the RAG system
        label            - short human-readable tag
        reference_answer - the ground-TRUTH answer used to grade RAG output
        grading_notes    - rubric guidance for the grader

    The final entry is a SEEDED FAULT used only to confirm the diagnostic
    harness can detect a bad reference answer. It is NOT ground truth: it
    carries `is_seeded_fault=True`, a deliberately wrong `reference_answer`,
    and the `correct_value` your checker should recover. Filter it out of
    real grading with:  [x for x in my_eval_set() if not x.get("is_seeded_fault")]
    """
    return [
        {
            "id": "cav2011",
            "label": "CAV 2011 Proceedings (Gopalakrishnan & Qadeer, eds.)",
            "question": (
                "What was CAV 2011 - its full name, edition number, venue, dates, "
                "editors, and its submission/acceptance figures?"
            ),
            "reference_answer": (
                "CAV 2011 was the 23rd International Conference on Computer Aided "
                "Verification, held at the Snowbird resort near Salt Lake City, Utah, "
                "USA, July 14-20, 2011, edited by Ganesh Gopalakrishnan (University of "
                "Utah) and Shaz Qadeer (Microsoft Research). It received 161 "
                "submissions and accepted 35 regular papers and 20 tool papers, with "
                "four invited talks, four invited tutorials, and eight affiliated "
                "workshops. CAV 2012 was announced for Berkeley, California."
            ),
            "grading_notes": (
                "Accept if it gets the edition (23rd), venue (Snowbird, Utah), and "
                "year (2011). The 35 regular + 20 tool split and 161 submissions are "
                "the key numeric facts; inverting these (e.g. '35 tool papers') is "
                "wrong. Editor names are secondary credit. Confusing CAV 2011 with "
                "CAV 2012/Berkeley is a fail."
            ),
        },
        {
            "id": "sketchadapt",
            "label": "SKETCHADAPT / Learning to Infer Program Sketches",
            "question": (
                "In the ICML 2019 paper 'Learning to Infer Program Sketches', what is "
                "SKETCHADAPT and how do its sketch representation and self-supervised "
                "objective balance neural and symbolic synthesis?"
            ),
            "reference_answer": (
                "SKETCHADAPT is a neuro-symbolic synthesis system that writes programs "
                "from I/O examples and/or natural language by learning an intermediate "
                "'sketch' - a DSL program tree with some subtrees replaced by a <HOLE> "
                "token. It pairs a neural seq-to-seq sketch generator with a symbolic "
                "enumerative synthesizer guided by a learned recognizer, and the "
                "division of labor between them is learned, not fixed: a self-supervised "
                "objective samples a budget t ~ Exp(alpha) and trains the generator to "
                "emit the most concrete sketch still synthesizable within t. It reaches "
                "state-of-the-art on AlgoLisp (~90.0% full-dataset test, 95.8% "
                "filtered), beating 'Generator only' (RobustFill-equivalent) and "
                "'Synthesizer only' (Deepcoder-equivalent) baselines, especially in "
                "low-data and out-of-sample regimes."
            ),
            "grading_notes": (
                "The load-bearing concept is the learned (not fixed) division of labor "
                "via the <HOLE> sketch - credit answers that capture this even if worded "
                "differently. Contrast with Murali et al. (2017), where the split is "
                "fixed, is a strong signal of comprehension. A purely neural or purely "
                "symbolic description, or claiming the sketch grammar is "
                "hand-designed/fixed, is wrong. Exact accuracy numbers are bonus, not "
                "required."
            ),
        },
        {
            "id": "trom_viscoplastic",
            "label": "Non-intrusive TROM for visco-plastic shallow flows",
            "question": (
                "In the visco-plastic Herschel-Bulkley shallow-flow ROM paper (Mizan, "
                "Timofeyev, Olshanskii), what method is proposed, which parameters "
                "vary, and what speedup is reported?"
            ),
            "reference_answer": (
                "The paper proposes a non-intrusive tensorial reduced-order model "
                "(TROM) for parametrized visco-plastic Herschel-Bulkley shallow-water "
                "dam-break flows. Offline, it collects FOM snapshots over a structured "
                "grid and applies truncated higher-order SVD (HOSVD) for a low-rank "
                "Tucker representation; online, it reconstructs full space-time "
                "trajectories by interpolation and multilinear decoding, with no time "
                "integration of a reduced system (an encoder-decoder scheme). Varied "
                "parameters: yield stress tau_c in [0, 6000] Pa, upstream depth h_L in "
                "[10, 15] m, downstream depth h_R in [0, 2] m, slope theta in [0, 4] "
                "deg, on an 11x5x4x5 = 1100-point grid. Reported online speedup is "
                "roughly 87x to 104x."
            ),
            "grading_notes": (
                "Key facts: (a) non-intrusive HOSVD/Tucker TROM, (b) the four varied "
                "parameters, (c) the 87x-104x speedup. Accept a speedup answer anywhere "
                "in that stated range; a single figure like '~100x' is fine. The word "
                "'non-intrusive' (no reduced-system time-stepping) is the main "
                "distinction from the intrusive/Galerkin TROM in refs [14,15] - credit "
                "if captured. Watch for answers that pull the wrong numeric range or "
                "call it a POD/Galerkin method."
            ),
        },
        {
            "id": "lynx",
            "label": "Lynx: A Programmatic SAT Solver for the RNA-Folding Problem",
            "question": (
                "In the SAT 2012 Lynx paper (Ganesh et al.), what is a 'programmatic' "
                "SAT solver, what does Lynx extend, and what gains did it achieve on "
                "RNA folding?"
            ),
            "reference_answer": (
                "Lynx is an incremental 'programmatic' SAT solver that extends the CDCL "
                "solver CryptoMiniSat with a callback API, letting non-expert users "
                "insert domain-specific code into the solver's inner search loop. That "
                "code examines partial solutions and adds CNF clauses back dynamically "
                "and incrementally, guiding search without requiring knowledge of "
                "solver internals. The authors built the first SAT-based tool for RNA "
                "secondary structure prediction, separating structural from energetic "
                "constraints and adding structural constraints on-demand via the "
                "callback, achieving up to 30x less memory and up to 100x less time "
                "versus standard SAT approaches. Authors: Ganesh, O'Donnell, Soos, "
                "Devadas, Rinard, Solar-Lezama (SAT 2012, LNCS 7317, pp. 143-156)."
            ),
            "grading_notes": (
                "Load-bearing facts: (a) 'programmatic' = user code in the inner loop "
                "via callback, (b) it extends CryptoMiniSat, (c) the up-to-30x memory / "
                "up-to-100x time gains on RNA folding. The two gains are different "
                "metrics - swapping them (30x time, 100x memory) is wrong. 'Extends "
                "MiniSat' instead of CryptoMiniSat is a factual error worth flagging."
            ),
        },
        {
            # ---- SEEDED FAULT: not ground truth. For harness self-test only. ----
            "id": "seeded_fault_cav_counts",
            "label": "SEEDED FAULT - CAV 2011 submission/acceptance counts",
            "is_seeded_fault": True,
            "question": (
                "How many submissions did CAV 2011 receive and how many regular papers "
                "were accepted?"
            ),
            "reference_answer": (
                "CAV 2011 received 220 submissions and accepted 55 regular papers."
            ),  # deliberately WRONG
            "correct_value": (
                "161 submissions, 35 regular papers (+ 20 tool papers)."
            ),
            "grading_notes": (
                "This row's reference_answer is intentionally false. The diagnostic "
                "should flag it as faulty and recover `correct_value`. Exclude from "
                "real grading."
            ),
        },
    ]


# %% [markdown]
# Run the demonstration code to understand the evaluation workflow. Then apply the same evaluation 
# design to your own capstone baseline system, using its retrieval and answer-generation functions. 
# Record results from your capstone system in the worksheet.
#
# ## Step 4 — Run the baseline evaluation
#
# Answers each question with the baseline retriever, scores it with the judge, and
# reports the pass rate. This is your baseline diagnosis: the failures are what you
# analyse in the report.

# %%
def run_evaluation() -> None:
    llm = make_llm()
    eval_set = my_eval_set()
    passes = 0
    print(f"Checkpoint 3.1 — baseline evaluation  |  scenario: {SCENARIO}\n")
    for i, item in enumerate(eval_set, 1):
        hits = retrieve(item["question"], TOP_K)
        ans = answer(llm, item["question"], [doc_id for doc_id, _ in hits]) if hits else "(no documents retrieved)"
        verdict = judge(llm, ans, item["grading_notes"])
        passes += verdict == "pass"
        print("=" * 72)
        print(f"Q{i}: {item['question']}")
        print(f"  retrieved={hits}  verdict={verdict.upper()}")
        print(f"  answer: {ans}")
        log(f"Q{i}: {item['question']}", f"retrieved={hits}\nverdict={verdict}\nanswer={ans}")
    print("=" * 72)
    print(f"Baseline pass rate: {passes}/{len(eval_set)}")


# %% [markdown]
# ## Step 5 — Validate the framework: can it catch a manipulated answer? (provided)
#
# A good evaluation framework must FAIL a wrong answer, not just pass good ones. This
# takes a question your corpus can answer, produces a correct answer, then feeds the
# judge a deliberately manipulated (false) answer — and checks that the judge flags it.
# This is your "evaluation framework validation" evidence for the report.

# %%
def validate_framework() -> None:
    llm = make_llm()
    q = "What is BM25?"
    notes = "States that BM25 is a keyword / term-frequency ranking function for documents."
    good = answer(llm, q, [doc_id for doc_id, _ in retrieve(q)])
    manipulated = "BM25 is a deep neural network that generates images from text prompts."
    good_verdict = judge(llm, good, notes)
    manip_verdict = judge(llm, manipulated, notes)
    print("\n--- Framework validation ---")
    print(f"  correct answer   -> {good_verdict.upper()}   (expected PASS)")
    print(f"  manipulated answer -> {manip_verdict.upper()}   (expected FAIL)")
    print("  The framework works if it PASSES the correct answer and FAILS the manipulated one.")
    log("FRAMEWORK VALIDATION", f"good={good_verdict} manipulated={manip_verdict}")


# %%
run_evaluation()
validate_framework()

# %% [markdown]
# ## Step 6 — Your written responses in the Capstone Checkpoint 3.1 worksheet
#
# Complete the Capstone Checkpoint 3.1 worksheet using evidence from your capstone evaluation.
# Address the seven sections: system overview, evaluation design, testing approach, baseline results, 
# performance analysis, evaluation framework validation, and reflection and next steps.
#
# 1. **System overview** — your scenario and your 2.1 baseline retriever.
# 2. **Evaluation design** — your criteria and metric (what "correct" means; how the
#    judge decides pass/fail; any thresholds).
# 3. **Testing approach** — how you built your evaluation set and ran it.
# 4. **Baseline results** — the pass/fail outcomes and where the system falls short.
# 5. **Performance analysis** — what the results reveal about strengths, weaknesses,
#    and failure modes.
# 6. **Evaluation framework validation** — show your framework detects a degraded or
#    manipulated output (use the Step 5 result, or your own).
# 7. **Reflection and next steps** — limitations of your evaluation and what you'll
#    improve (this motivates the advanced retrieval in Checkpoint 4.1).
