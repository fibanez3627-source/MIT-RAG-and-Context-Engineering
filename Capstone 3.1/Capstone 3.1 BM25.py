import os
import re
from datetime import datetime
from pathlib import Path

from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = "openai/gpt-5.4-mini"  # Make sure this matches a valid model on OpenRouter
TEMPERATURE = 0.2
TOP_K = 3
LOG_PATH = Path.cwd() / "checkpoint_3_1_evaluation.log"

SCENARIO = "research_papers"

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


def simple_tokenize(text: str) -> list[str]:
    """Simple tokenizer that extracts alphanumeric words and lowercases them."""
    return re.findall(r"[a-z0-9]+", text.lower())


class Bm25Retriever:
    def __init__(self, pdf_dir: str, top_k: int = 3):
        self._pdf_dir = Path(pdf_dir)
        self._top_k = top_k
        self._chunks = []  # We now store chunks instead of whole PDFs
        self._index_pdfs()

    def _index_pdfs(self) -> None:
        print(f"Indexing PDFs in {self._pdf_dir} with Chunking...")
        tokenized_corpus = []
        
        if not self._pdf_dir.exists():
            print(f"Warning: Directory '{self._pdf_dir}' does not exist. Please check the path.")
            self._bm25 = BM25Okapi([[]])
            return
            
        # 1. Initialize the text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""]
        )
            
        for pdf_file in sorted(self._pdf_dir.glob("*.pdf")):
            try:
                reader = PdfReader(pdf_file)
                full_text = " ".join(page.extract_text() for page in reader.pages if page.extract_text())
                
                # 2. Split the document text into smaller chunks
                doc_chunks = text_splitter.split_text(full_text)
                
                # 3. Store and tokenize each chunk individually
                for i, chunk_text in enumerate(doc_chunks):
                    chunk_id = f"{pdf_file.name}_chunk{i}"
                    self._chunks.append({
                        "id": chunk_id, 
                        "source": pdf_file.name,
                        "text": chunk_text
                    })
                    tokenized_corpus.append(simple_tokenize(chunk_text))
                    
            except Exception as e:
                print(f"Failed to read {pdf_file.name}: {e}")
                
        if tokenized_corpus:
            self._bm25 = BM25Okapi(tokenized_corpus)
            print(f"Indexed {len(self._chunks)} total chunks from the PDFs.")
        else:
            self._bm25 = BM25Okapi([[]])
            print("No valid PDFs found to index.")

    def retrieve(self, query: str) -> list[dict]:
        """Returns the top_k retrieved chunks as a list of dicts."""
        if not self._chunks:
            return []
            
        tokenized_query = simple_tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)
        
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:self._top_k]
        return [self._chunks[i] for i in top_indices if scores[i] > 0]


def answer_with_docs(llm: ChatOpenAI, query: str, docs: list[dict]) -> str:
    if not docs:
        return "(no documents retrieved)"
        
    # We no longer need to strictly truncate to [:1500] because our chunks 
    # are naturally limited to 1000 characters by the TextSplitter!
    context = "\n\n".join(f"[{d['id']}] {d['text']}" for d in docs)
    messages = [
        SystemMessage(content=ANSWER_SYSTEM),
        HumanMessage(content=f"Documents:\n{context}\n\nQuestion: {query}"),
    ]
    return llm.invoke(messages).content


def judge(llm: ChatOpenAI, answer_text: str, grading_notes: str) -> str:
    messages = [
        SystemMessage(content=JUDGE_SYSTEM),
        HumanMessage(content=f"ANSWER:\n{answer_text}\n\nGRADING NOTES:\n{grading_notes}\n\nVerdict (pass/fail):"),
    ]
    verdict = llm.invoke(messages).content.strip().lower()
    return "pass" if "pass" in verdict else "fail"


def my_eval_set() -> list[dict]:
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
            "id": "seeded_fault_cav_counts",
            "label": "SEEDED FAULT - CAV 2011 submission/acceptance counts",
            "is_seeded_fault": True,
            "question": (
                "How many submissions did CAV 2011 receive and how many regular papers "
                "were accepted?"
            ),
            "reference_answer": (
                "CAV 2011 received 220 submissions and accepted 55 regular papers."
            ), 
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


def run_evaluation() -> None:
    llm = make_llm()
    eval_set = my_eval_set()
    passes = 0
    
    # Change "PDF Validación 3.1" to the exact path where your PDFs are stored.
    retriever = Bm25Retriever(pdf_dir="PDF Validación 3.1", top_k=TOP_K)
    
    print(f"\nCheckpoint 3.1 — baseline evaluation  |  scenario: {SCENARIO}\n")
    
    # Exclude the seeded fault for real grading
    valid_items = [x for x in eval_set if not x.get("is_seeded_fault")]

    for i, item in enumerate(valid_items, 1):
        retrieved_docs = retriever.retrieve(item["question"])
        
        # We now log the chunk IDs (e.g., 'DBLP_conf_cav_2011.pdf_chunk14')
        doc_names = [d["id"] for d in retrieved_docs]
        
        ans = answer_with_docs(llm, item["question"], retrieved_docs)
        verdict = judge(llm, ans, item["grading_notes"])
        passes += verdict == "pass"
        
        print("=" * 72)
        print(f"Q{i}: {item['question']}")
        print(f"  retrieved={doc_names}  verdict={verdict.upper()}")
        print(f"  answer: {ans}")
        log(f"Q{i}: {item['question']}", f"retrieved={doc_names}\nverdict={verdict}\nanswer={ans}")
        
    print("=" * 72)
    print(f"Baseline pass rate: {passes}/{len(valid_items)}")


def validate_framework() -> None:
    llm = make_llm()
    q = "What is BM25?"
    notes = "States that BM25 is a keyword / term-frequency ranking function for documents."
    
    # Using a mock document to validate the framework logic independently of your PDF folder
    mock_docs = [{"id": "mock_doc1.pdf", "text": "BM25 is a keyword ranking function that scores documents by term frequency and inverse document frequency."}]
    good = answer_with_docs(llm, q, mock_docs)
    manipulated = "BM25 is a deep neural network that generates images from text prompts."
    
    good_verdict = judge(llm, good, notes)
    manip_verdict = judge(llm, manipulated, notes)
    
    print("\n--- Framework validation ---")
    print(f"  correct answer     -> {good_verdict.upper()}   (expected PASS)")
    print(f"  manipulated answer -> {manip_verdict.upper()}   (expected FAIL)")
    print("  The framework works if it PASSES the correct answer and FAILS the manipulated one.")
    log("FRAMEWORK VALIDATION", f"good={good_verdict} manipulated={manip_verdict}")


if __name__ == "__main__":
    run_evaluation()
    validate_framework()