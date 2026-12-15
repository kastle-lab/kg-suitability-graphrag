import csv
import glob
import json
import re
import string
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# ==============================================================================
# 1. PATHS & CONFIGURATION
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

RESULTS_DIR = SCRIPT_DIR / "results"
OUTPUT_DIR = SCRIPT_DIR / "eval"
CQS_DIR = PROJECT_ROOT / "cqs"

# Toggle which bridge modes to run
RUN_SINGLE_BRIDGE = True
RUN_MULTI_BRIDGE = True

# Isolated output toggles:
# Set GENERATE_ROW_RESULTS = True and GENERATE_SUMMARIES = False to ONLY create
# the row-level CSVs without recreating summaries, class metrics, or rejection files.
GENERATE_ROW_RESULTS = True
GENERATE_SUMMARIES = True

# Set True ONLY if JSON null / missing responses should count as "no_kg"
# instead of "invalid_prediction". Literal string "None" is always allowed as "no_kg".
ALLOW_NULL_RESPONSE_AS_NO_KG = False

# Exact model -> folder mappings under scripts/results/<folder>/jsonl
LOCAL_MODEL_DIR_MAP: Dict[str, str] = {
    "qwen3.8-27b-bf16": "qwen",
    "mistral-small-4-final-latest": "mistral-small-4",
    "gpt-oss-120b": "gpt-oss",
    "gpt-6-sol": "gpt-6-sol",
    "gpt-6-luna": "gpt-6-luna",
}

PROPRIETARY_MODEL_DIR_MAP: Dict[str, str] = {
    "gemini-2.5-pro": "gemini",
}

LOCAL_MODELS: List[str] = [
    "qwen3.8-27b-bf16",
    "mistral-small-4-final-latest",
    "gpt-oss-120b",
    "gpt-6-sol",
    "gpt-6-luna",
]

PROPRIETARY_MODELS: List[str] = [
    "gemini-2.5-pro",
]

# Subfolder names inside results/gemini/jsonl/
PROPRIETARY_SINGLE_SUBDIR = "kg-sel-outputs-single-bridge"
PROPRIETARY_MULTI_SUBDIR = "kg-sel-outputs-mul-bridge"

# Maps shorthand names in multi-bridge CQ filenames (e.g. 3bridge_kwg_gmo_core_scholar.txt)
# to canonical KG names
KG_FILENAME_MAPPING: Dict[str, str] = {
    "kwg": "kwg",
    "currkg": "currkg",
    "enslaved": "enslaved",
    "gmo": "gmo",
    "core_scholar": "core_scholar_rich",
}

# ==============================================================================
# KG SELECTION CONSTANTS, ALIASES, PATTERNS & ROW SCHEMAS
# ==============================================================================
NO_KG_CLASS = "no_kg"
INVALID_PREDICTION_CLASS = "invalid_prediction"
SINGLE_CLASSES = ["kwg", "enslaved", "currkg", "gmo", "core_scholar_rich", NO_KG_CLASS]

# Canonical KG -> accepted surface forms (matched case-insensitively after formatting cleanup)
KG_ALIASES: Dict[str, List[str]] = {
    "kwg": [
        "kwg",
        "kg-kwg",
        "k wg",
        "kgw",
        "kg-kgw",
    ],
    "enslaved": [
        "enslaved",
        "kg-enslaved",
    ],
    "currkg": [
        "currkg",
        "kg-currkg",
        "prowl-to-onto-26/currkg",
    ],
    "gmo": [
        "gmo",
        "kg-gmo",
        "gbo",
        "kg-gbo",
    ],
    "core_scholar_rich": [
        "core_scholar_rich",
        "kg-core_scholar_rich",
        "core_scholar",
        "kg-core_scholar",
        "core_scholarly_work",
        "kg-core_scholarly_work",
        "coreschema_rich",
        "kg-coreschema_rich",
        "corescholar",
        "kg-corescholar",
        "corescholar_rich",
        "kg-corescholar_rich",
        "coresr",
        "kg-coresr",
        "coresr-ont",
        "kg-coresr-ont",
    ],
}

KNOWN_KG_NAMES = set(KG_ALIASES.keys())

ALIAS_TO_CANONICAL: Dict[str, str] = {
    " ".join(alias.lower().split()): canonical
    for canonical, aliases in KG_ALIASES.items()
    for alias in aliases
}

KG_NAME_PATTERN = re.compile(
    r"(?<![a-z0-9_])(?:"
    + "|".join(
        re.escape(alias).replace(r"\ ", r"\s+")
        for alias in sorted(ALIAS_TO_CANONICAL.keys(), key=len, reverse=True)
    )
    + r")(?![a-z0-9_])",
    re.IGNORECASE,
)

NO_KG_PHRASE = "no kg can be selected based on the provided schema contexts"
STANDALONE_NO_KG_PATTERN = re.compile(
    r"^(?:"
    r"0"
    r"|none"
    r"|no[_\s]+(?:kg|knowledge\s+graph)"
    r"|no\s+kg\s+can\s+be\s+selected\s+based\s+on\s+the\s+provided\s+schema\s+contexts"
    r")$",
    re.IGNORECASE,
)
NO_KG_CONCLUSION_PATTERN = re.compile(
    r"\b(?:"
    r"no (?:single )?(?:kg|knowledge graph|graph) (?:can|could|should) (?:be )?"
    r"(?:selected|used|chosen|suitable|adequately answer|answer|fulfill|satisfy)"
    r"|no (?:single )?(?:kg|knowledge graph|graph) is (?:suitable|appropriate|relevant)"
    r"|no suitable (?:kg|knowledge graph|graph) (?:can|could) (?:be )?selected"
    r"|(?:cannot|can'?t|unable to) select (?:a )?(?:suitable|relevant|appropriate )?"
    r"(?:kg|knowledge graph|graph)"
    r"|none of (?:the )?(?:provided|available|existing|current|examined)? ?"
    r"(?:knowledge )?(?:graphs|kgs|schemas|them)[^\n.!?]{0,300}?"
    r"(?:contain|cover|model|support|represent|suit)"
    r"|no (?:kg|knowledge graph|graph) seems to (?:directly )?(?:address|cover|support|fit)"
    r")\b",
    re.IGNORECASE | re.DOTALL,
)

# Matches explicit final-answer cues near the end of a response (e.g., "Answer: enslaved")
EXPLICIT_ANSWER_LABEL_PATTERN = re.compile(
    r"(?:^|[\n.!?])\s*[#>\-\s]*"
    r"(?:final\s+(?:answer|selection|choice|kgs?|output|result)"
    r"|answer|selected\s+kgs?|chosen\s+kgs?|target\s+kgs?)"
    r"\s*[:\-]\s*(.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)

UNICODE_PUNCT_TABLE = str.maketrans(
    {
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen (e.g., KG‑core_scholar_rich)
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2015": "-",  # horizontal bar
        "\u2212": "-",  # minus sign
        "\u2018": "'",  # left single curly quote
        "\u2019": "'",  # right single curly quote
        "\u201a": "'",  # single low-9 quote
        "\u201c": '"',  # left double curly quote
        "\u201d": '"',  # right double curly quote
        "\u201e": '"',  # double low-9 quote
        "\u00ab": '"',  # left guillemet
        "\u00bb": '"',  # right guillemet
        "\u00b4": "'",  # acute accent used as quote
        "\u00a0": " ",  # non-breaking space
    }
)

SINGLE_ROW_FIELDS: List[str] = [
    "source_file",
    "line",
    "model",
    "question",
    "kg",
    "representation",
    "prompt_type",
    "temperature_label",
    "cq_complexity",
    "got",
    "expected_class",
    "predicted_class",
    "exact_match",
]

MULTI_ROW_FIELDS: List[str] = [
    "source_file",
    "line",
    "model",
    "question",
    "kg",
    "representation",
    "prompt_type",
    "temperature_label",
    "num_bridges",
    "expected",
    "got",
    "exact_match",
    "partial_match",
    "complete_mismatch",
    "precision_retrieval_rate",
    "incorrect_fdr_rate",
    "recall_hit_rate",
    "miss_rate",
    "f1_score",
]


# ==============================================================================
# TEXT, FORMATTING CLEANUP, ANSWER PARSING & CQ GROUND-TRUTH UTILITIES
# ==============================================================================
def normalize_unicode_punct(text: str) -> str:
    return (text or "").translate(UNICODE_PUNCT_TABLE)


def strip_formatting_chars(text: str) -> str:
    """
    Remove quote/markdown wrappers ("", '', ``, ****, _..._, fenced code blocks)
    up front so wrapped answers like **kwg**, ``0``, ""None"", or ''k wg'' parse
    identically to plain text while preserving internal underscores and contractions.
    """
    cleaned = normalize_unicode_punct(text)
    if not cleaned:
        return ""

    # Strip multiline markdown fence headers (e.g., ```text\n...\n```)
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*[ \t]*\r?\n", "\n", cleaned)

    # Remove ", `, and *; keep a space only if directly between two alphanumeric chars
    cleaned = re.sub(r'(?<=[a-zA-Z0-9])["`*]+(?=[a-zA-Z0-9])', " ", cleaned)
    cleaned = re.sub(r'["`*]+', "", cleaned)

    # Remove repeated single quotes ('') and boundary single quotes ('kwg', '0')
    # while keeping contractions/possessives like can't or enslaved's intact
    cleaned = re.sub(r"'{2,}|(?<![a-zA-Z])'|'(?![a-zA-Z])", "", cleaned)

    # Remove leading/trailing markdown underscores (_kwg_, __None__) without
    # disturbing internal underscores (core_scholar_rich, no_kg)
    cleaned = re.sub(r"(?<![a-zA-Z0-9])_+|_+(?![a-zA-Z0-9])", "", cleaned)

    return cleaned


def normalize_text(text: str) -> str:
    lowered = normalize_unicode_punct(text).lower().strip()
    return lowered.translate(str.maketrans("", "", string.punctuation))


def _strip_answer_wrappers(text: str) -> str:
    """Strip formatting chars, list bullets, brackets, and trailing punctuation."""
    cleaned = strip_formatting_chars(text).strip()
    cleaned = re.sub(r"^(?:[-•]|\d+[.)])\s*", "", cleaned)
    prev = None
    while cleaned != prev:
        prev = cleaned
        cleaned = cleaned.strip(" \t\r\n[]().!;:")
    return " ".join(cleaned.split())


def _match_canonical_kgs(text: str) -> Set[str]:
    cleaned = strip_formatting_chars(text)
    found: Set[str] = set()
    for match in KG_NAME_PATTERN.finditer(cleaned):
        key = " ".join(match.group(0).lower().split())
        canonical = ALIAS_TO_CANONICAL.get(key)
        if canonical:
            found.add(canonical)
    return found


def _is_standalone_no_kg(segment: str) -> bool:
    unwrapped = _strip_answer_wrappers(segment)
    if not unwrapped:
        return False
    if STANDALONE_NO_KG_PATTERN.fullmatch(unwrapped):
        return True
    return NO_KG_PHRASE in normalize_text(unwrapped) and not _match_canonical_kgs(unwrapped)


def _is_pure_kg_segment(segment: str) -> bool:
    """Return True if segment consists solely of recognized KG aliases + connectors/punctuation."""
    cleaned = strip_formatting_chars(segment).strip()
    if not cleaned or not _match_canonical_kgs(cleaned):
        return False
    without_bullets = re.sub(r"(?m)^\s*(?:[-•]|\d+[.)])\s*", " ", cleaned)
    without_kgs = KG_NAME_PATTERN.sub(" ", without_bullets)
    without_connectors = re.sub(r"\b(?:and|or)\b", " ", without_kgs, flags=re.IGNORECASE)
    leftover = re.sub(r"[\s,;/&\.\(\)\[\]\{\}!\-:]+", "", without_connectors)
    return leftover == ""


def _is_pure_answer_segment(segment: str) -> bool:
    return _is_standalone_no_kg(segment) or _is_pure_kg_segment(segment)


def _extract_trailing_answer_segment(cleaned_text: str) -> Optional[str]:
    """
    Minimal parser for responses containing reasoning text followed by a concise
    trailing answer such as 'Answer: enslaved', ': kwg', ': 0', or ': None'.
    Expects formatting chars ("", '', ``, ****) to already be stripped.
    """
    cleaned = cleaned_text.strip()
    if not cleaned:
        return None

    # 1. Explicit answer label near the tail (e.g., "Answer: enslaved", "Final Answer: None")
    tail_window = cleaned[-400:]
    explicit_matches = list(EXPLICIT_ANSWER_LABEL_PATTERN.finditer(tail_window))
    if explicit_matches:
        candidate = explicit_matches[-1].group(1).strip()
        if _is_pure_answer_segment(candidate):
            return candidate
        if len(candidate) <= 200 and (
            _is_standalone_no_kg(candidate)
            or NO_KG_CONCLUSION_PATTERN.search(candidate)
            or _match_canonical_kgs(candidate)
        ):
            return candidate

    # 2. Generic ": <answer>" format near the end (e.g., "...is: kwg", ": k wg", ": 0")
    colon_window = cleaned[-300:]
    colon_matches = list(re.finditer(r"(?<!http)(?<!https):", colon_window, flags=re.IGNORECASE))
    if colon_matches:
        last_colon = colon_matches[-1]
        before_colon_line = colon_window[: last_colon.start()].rsplit("\n", 1)[-1]
        after_colon = colon_window[last_colon.end() :].strip()
        # Guard against per-KG breakdown bullets like "- enslaved: None"
        prefix_unwrapped = _strip_answer_wrappers(before_colon_line)
        prefix_ends_with_kg = bool(
            re.search(KG_NAME_PATTERN.pattern + r"\s*$", prefix_unwrapped, flags=re.IGNORECASE)
        )
        if not prefix_ends_with_kg and _is_pure_answer_segment(after_colon):
            return after_colon

    # 3. Standalone final line(s) consisting strictly of KG alias(es) or no_kg token(s)
    non_empty_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    trailing_pure_lines: List[str] = []
    for line in reversed(non_empty_lines):
        if _is_pure_answer_segment(line):
            trailing_pure_lines.append(line)
        else:
            break
    if trailing_pure_lines:
        return "\n".join(reversed(trailing_pure_lines))

    return None


def extract_model_prediction(response_text: Optional[str]) -> Tuple[Set[str], bool]:
    """
    Return (canonical_kg_set, is_no_kg) for a model response.
    Strips quote/markdown formatting first, prioritizes concise trailing answers,
    and falls back to full-response scanning.
    """
    if response_text is None:
        return set(), ALLOW_NULL_RESPONSE_AS_NO_KG

    cleaned = strip_formatting_chars(response_text).strip()
    if not cleaned:
        return set(), ALLOW_NULL_RESPONSE_AS_NO_KG

    # Check whole response first for short standalone answers ("0", "None", "kgw", etc.)
    if _is_standalone_no_kg(cleaned):
        return set(), True
    if _is_pure_kg_segment(cleaned):
        return _match_canonical_kgs(cleaned), False

    # Check trailing final-answer segment ("Answer: enslaved", ": kwg", etc.)
    trailing = _extract_trailing_answer_segment(cleaned)
    if trailing is not None:
        if _is_standalone_no_kg(trailing):
            return set(), True
        trailing_kgs = _match_canonical_kgs(trailing)
        if trailing_kgs:
            last_kg_end = list(KG_NAME_PATTERN.finditer(trailing))[-1].end()
            if any(m.end() >= last_kg_end for m in NO_KG_CONCLUSION_PATTERN.finditer(trailing)):
                return set(), True
            return trailing_kgs, False
        if NO_KG_CONCLUSION_PATTERN.search(trailing):
            return set(), True

    # Fallback: full-text abstention check, then full-text KG extraction
    if NO_KG_PHRASE in normalize_text(cleaned):
        return set(), True

    known_kg_matches = list(KG_NAME_PATTERN.finditer(cleaned))
    last_known_kg_end = known_kg_matches[-1].end() if known_kg_matches else 0
    if any(match.end() >= last_known_kg_end for match in NO_KG_CONCLUSION_PATTERN.finditer(cleaned)):
        return set(), True

    return _match_canonical_kgs(cleaned), False


def parse_kg_set(text: str) -> Set[str]:
    cleaned = strip_formatting_chars(text or "")
    if _is_standalone_no_kg(cleaned) or NO_KG_PHRASE in normalize_text(cleaned):
        return set()
    return _match_canonical_kgs(cleaned)


def is_no_kg_response(text: Optional[str]) -> bool:
    _, is_no_kg = extract_model_prediction(text)
    return is_no_kg


def predicted_single_class(got_set: Set[str], response_text: Optional[str] = None) -> str:
    if response_text is not None:
        extracted_set, is_no_kg = extract_model_prediction(response_text)
        if is_no_kg:
            return NO_KG_CLASS
        got_set = extracted_set
    elif ALLOW_NULL_RESPONSE_AS_NO_KG:
        return NO_KG_CLASS

    if not got_set:
        return INVALID_PREDICTION_CLASS
    if len(got_set) == 1:
        predicted = next(iter(got_set))
        if predicted in SINGLE_CLASSES:
            return predicted
    return INVALID_PREDICTION_CLASS


def expected_single_class(expected_str: str) -> str:
    """Map ground-truth source labels (including consolidated_kgs) to evaluation classes."""
    cleaned = (expected_str or "").strip()
    if not cleaned or cleaned.lower() in {"consolidated_kgs", "no_kg", "none"}:
        return NO_KG_CLASS
    canonical = _match_canonical_kgs(cleaned)
    if len(canonical) == 1:
        return next(iter(canonical))
    return cleaned


def build_cq_ground_truth_map(cqs_dir: Path = CQS_DIR) -> Dict[str, List[Dict[str, Any]]]:
    """Load ground-truth CQ metadata from ../cqs/*.txt."""
    question_to_meta: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not cqs_dir.is_dir():
        print(f"  [WARN] CQs directory not found: {cqs_dir}")
        return question_to_meta

    for filepath_str in sorted(glob.glob(str(cqs_dir / "*.txt"))):
        path = Path(filepath_str)
        filename = path.name

        if "3bridge" in filename:
            num_bridges = 3
        elif "2bridge" in filename:
            num_bridges = 2
        else:
            num_bridges = 1

        if num_bridges > 1:
            found_kgs = [
                full_kg for shorthand, full_kg in KG_FILENAME_MAPPING.items() if shorthand in filename
            ]
            expected_raw = ", ".join(found_kgs) if found_kgs else path.stem
        else:
            expected_raw = path.stem

        expected_set = parse_kg_set(expected_raw)
        expected_str = (
            "consolidated_kgs"
            if expected_raw == "consolidated_kgs"
            else ", ".join(sorted(expected_set))
        )

        with open(path, "r", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle if line.strip()]

        for idx, question in enumerate(lines, start=1):
            q_norm = normalize_text(question)
            complexity = "unknown"
            if num_bridges == 1:
                if expected_raw == "consolidated_kgs":
                    if idx <= 10:
                        complexity = "simple"
                    elif idx <= 20:
                        complexity = "moderate"
                    else:
                        complexity = "complex"
                elif idx <= 5:
                    complexity = "simple"
                elif idx <= 10:
                    complexity = "moderate"
                else:
                    complexity = "complex"

            question_to_meta[q_norm].append(
                {
                    "expected_set": expected_set,
                    "expected_str": expected_str,
                    "num_bridges": num_bridges,
                    "cq_index": idx,
                    "cq_complexity": complexity,
                }
            )

    return question_to_meta


def resolve_question_meta(
    q_norm: str,
    question_to_meta: Dict[str, List[Dict[str, Any]]],
    occurrence_counts: Dict[str, int],
    is_multi: bool,
    occurrence_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    metas = [
        m for m in question_to_meta.get(q_norm, [])
        if (m["num_bridges"] > 1) == is_multi
    ]
    if not metas:
        return None
    if len(metas) == 1:
        return metas[0]

    counter_key = occurrence_key if occurrence_key is not None else q_norm
    occurrence_index = occurrence_counts[counter_key]
    occurrence_counts[counter_key] += 1
    return metas[occurrence_index % len(metas)]


# ==============================================================================
# FILE ITERATION & METADATA PARSERS
# ==============================================================================
def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                record = json.loads(line)
                record["_line_number"] = line_number
                record["_source_file"] = path.name
                yield record


def _normalize_temp_label(raw_temp: str) -> Tuple[Optional[float], str]:
    cleaned = (raw_temp or "").strip()
    if not cleaned:
        return None, ""
    num_str = cleaned[4:] if cleaned.startswith("temp") else cleaned
    try:
        val = float(num_str)
        return val, f"temp{val:.1f}"
    except ValueError:
        label = cleaned if cleaned.startswith("temp") else f"temp{cleaned}"
        return None, label


def _canonicalize_representation(raw_rep: str) -> str:
    lowered = (raw_rep or "").lower()
    if "nen" in lowered and "axiom" in lowered:
        return "nen-axiom"
    if "nen" in lowered:
        return "nen"
    if "axiom" in lowered:
        return "axiom"
    if "ttl" in lowered:
        return "ttl"
    return raw_rep.strip() if raw_rep.strip() else "Unknown"


def parse_local_filename_metadata(filename: str, model_name: str) -> Dict[str, Any]:
    """
    Parse local model filenames formatted like:
      kg_mul_sel__cq-3bridge_kwg_gmo_core_scholar__kg-kwg-enslaved-currkg-gmo-core_scholar_rich__rep-ttl__rop__1.0__model-qwen3.8-27b-bf16.jsonl
      kg_sel__cq-kwg-enslaved-currkg-gmo-core_scholar_rich-consolidated_kgs__kg-kwg-enslaved-currkg-gmo-core_scholar_rich-consolidated_kgs__rep-ttl__rop__1.0__model-qwen3.8-27b-bf16.jsonl
    """
    stem = Path(filename).stem
    parts = stem.split("__")
    task = parts[0] if parts else ""

    meta: Dict[str, Any] = {
        "task": task,
        "is_multi": task == "kg_mul_sel",
        "cq_tag": "",
        "candidate_kgs": [],
        "representation": "Unknown",
        "prompt_type": "",
        "temperature": None,
        "temperature_label": "",
        "model": model_name,
    }

    for part in parts[1:]:
        if part.startswith("cq-"):
            meta["cq_tag"] = part[3:]
        elif part.startswith("kg-"):
            meta["candidate_kgs"] = [x for x in part[3:].split("-") if x]
        elif part.startswith("rep-"):
            meta["representation"] = _canonicalize_representation(part[4:])
        elif part.startswith("model-"):
            meta["model"] = part[6:]
        elif re.fullmatch(r"(?:temp)?[+-]?\d+(?:\.\d+)?", part):
            temp_val, temp_label = _normalize_temp_label(part)
            meta["temperature"] = temp_val
            meta["temperature_label"] = temp_label
        elif not meta["prompt_type"]:
            meta["prompt_type"] = part

    return meta


def parse_proprietary_key(request_key: str) -> Dict[str, Any]:
    """
    Parse proprietary JSONL 'key' strings, extracting representation, prompt_type,
    temperature_label, and the competency question text.
    """
    metadata: Dict[str, Any] = {
        "task": "",
        "representation": "Unknown",
        "prompt_type": "",
        "temperature": None,
        "temperature_label": "",
        "question_from_key": "",
    }
    if not request_key:
        return metadata

    match = re.search(r"-([^-]+)-temp([+-]?\d+(?:\.\d+)?)-(.*)", request_key)
    if match:
        prompt_type = match.group(1).strip()
        temp_val, temp_label = _normalize_temp_label(match.group(2).strip())
        q_raw = match.group(3).strip()

        prefix_parts = request_key[: match.start()].split("-")
        task = prefix_parts[0] if prefix_parts else ""
        rep_raw = "-".join(prefix_parts[1:]) if len(prefix_parts) > 1 else ""

        metadata.update(
            {
                "task": task,
                "representation": _canonicalize_representation(rep_raw),
                "prompt_type": prompt_type,
                "temperature": temp_val,
                "temperature_label": temp_label,
                "question_from_key": q_raw,
            }
        )
    return metadata


def get_candidate_text(record: Dict[str, Any]) -> Optional[str]:
    candidates = record.get("response", {}).get("candidates")
    if not candidates:
        return None
    try:
        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        text = "".join(part.get("text", "") for part in parts if isinstance(part, dict))
        return text.strip() if text and text.strip() else None
    except (KeyError, IndexError, TypeError):
        return None


def get_competency_question_from_request(record: Dict[str, Any]) -> str:
    request = record.get("request", {}) or {}
    contents = request.get("contents", []) or []
    text = "\n".join(
        part.get("text", "")
        for content in contents
        for part in (content.get("parts", []) or [])
        if isinstance(part, dict)
    )
    match = re.search(
        r"competency question:\s*(.*?)(?:\n\n|\nRequirements:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        return " ".join(match.group(1).split())
    return ""


# ==============================================================================
# MODEL RECORD LOADERS (LOCAL vs PROPRIETARY)
# ==============================================================================
def _build_evaluated_row(
    *,
    source_file: str,
    line_number: int,
    model_name: str,
    question: str,
    kg_label: str,
    expected_str: str,
    expected_set: Set[str],
    num_bridges: int,
    cq_complexity: str,
    representation: str,
    prompt_type: str,
    temperature: Optional[float],
    temperature_label: str,
    response_text: Optional[str],
    is_multi: bool,
) -> Dict[str, Any]:
    got_set, is_no_kg = extract_model_prediction(response_text)

    if is_multi:
        if is_no_kg:
            got_set = set()
            got_str = NO_KG_CLASS
        elif got_set:
            got_str = ", ".join(sorted(got_set))
        else:
            got_str = INVALID_PREDICTION_CLASS

        matches_set = got_set.intersection(expected_set)
        misses_set = expected_set.difference(got_set)
        spurious_set = got_set.difference(expected_set)

        exact_match = 1 if (got_set == expected_set) else 0
        complete_mismatch = 1 if (len(matches_set) == 0) else 0
        partial_match = 1 if (len(matches_set) > 0 and not exact_match) else 0

        precision = len(matches_set) / len(got_set) if got_set else 0.0
        fdr = len(spurious_set) / len(got_set) if got_set else 0.0
        recall = len(matches_set) / len(expected_set) if expected_set else 0.0
        miss_rate = len(misses_set) / len(expected_set) if expected_set else 0.0
        f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "source_file": source_file,
            "line": line_number,
            "model": model_name,
            "question": question,
            "kg": kg_label,
            "representation": representation,
            "prompt_type": prompt_type,
            "temperature": temperature,
            "temperature_label": temperature_label,
            "num_bridges": num_bridges,
            "expected": expected_str,
            "got": got_str,
            "exact_match": exact_match,
            "partial_match": partial_match,
            "complete_mismatch": complete_mismatch,
            "precision_retrieval_rate": round(precision, 4),
            "incorrect_fdr_rate": round(fdr, 4),
            "recall_hit_rate": round(recall, 4),
            "miss_rate": round(miss_rate, 4),
            "f1_score": round(f1_score, 4),
        }

    # Single-bridge: record no_kg when the model actively abstained
    if is_no_kg:
        got_str = NO_KG_CLASS
        pred_class = NO_KG_CLASS
    elif got_set:
        got_str = ", ".join(sorted(got_set))
        pred_class = (
            next(iter(got_set))
            if len(got_set) == 1 and next(iter(got_set)) in SINGLE_CLASSES
            else INVALID_PREDICTION_CLASS
        )
    else:
        got_str = INVALID_PREDICTION_CLASS
        pred_class = INVALID_PREDICTION_CLASS

    exp_class = expected_single_class(expected_str)
    exact_match = 1 if pred_class == exp_class else 0

    return {
        "source_file": source_file,
        "line": line_number,
        "model": model_name,
        "question": question,
        "kg": kg_label,
        "representation": representation,
        "prompt_type": prompt_type,
        "temperature": temperature,
        "temperature_label": temperature_label,
        "cq_complexity": cq_complexity,
        "got": got_str,
        "expected_class": exp_class,
        "predicted_class": pred_class,
        "exact_match": exact_match,
    }


def load_local_model_records(
    model_name: str,
    question_to_meta: Dict[str, List[Dict[str, Any]]],
    is_multi: bool,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    folder_name = LOCAL_MODEL_DIR_MAP.get(model_name)
    if not folder_name:
        print(f"  [WARN] Unconfigured local model: '{model_name}'")
        return rows

    jsonl_dir = RESULTS_DIR / folder_name / "jsonl"
    if not jsonl_dir.is_dir():
        print(f"  [WARN] Local JSONL directory not found: {jsonl_dir}")
        return rows

    expected_task_prefix = "kg_mul_sel" if is_multi else "kg_sel"
    pattern = str(jsonl_dir / f"{expected_task_prefix}__*__model-{model_name}.jsonl")
    matched_files = sorted(glob.glob(pattern))

    if not matched_files:
        print(f"  [WARN] No files matching '{pattern}'")
        return rows

    occurrence_counts: Dict[str, int] = defaultdict(int)

    for path_str in matched_files:
        path = Path(path_str)
        file_meta = parse_local_filename_metadata(path.name, model_name)
        print(f"  [INFO] Loading local JSONL: {path}")

        for rec in iter_jsonl(path):
            question = str(
                rec.get("CQ")
                or rec.get("competency_question")
                or rec.get("question")
                or rec.get("cq")
                or ""
            ).strip()
            q_norm = normalize_text(question)
            cq_meta = resolve_question_meta(
                q_norm,
                question_to_meta,
                occurrence_counts,
                is_multi=is_multi,
                occurrence_key=f"{path.name}:{q_norm}",
            )

            if not cq_meta and not rec.get("expected"):
                continue

            expected_str = str(rec["expected"]) if rec.get("expected") else cq_meta["expected_str"]
            expected_set = parse_kg_set(expected_str) if rec.get("expected") else cq_meta["expected_set"]
            num_bridges = (
                int(rec["num_bridges"])
                if rec.get("num_bridges") is not None
                else (cq_meta["num_bridges"] if cq_meta else (2 if is_multi else 1))
            )
            cq_complexity = (
                str(rec["cq_complexity"])
                if rec.get("cq_complexity") in {"simple", "moderate", "complex"}
                else (cq_meta["cq_complexity"] if cq_meta else "unknown")
            )
            kg_label = expected_str if is_multi else expected_single_class(expected_str)

            # Read final assistant answer from Analysis_Result (avoid scanning thinking trace in Analysis_Raw)
            raw_resp = (
                rec.get("Analysis_Result")
                if "Analysis_Result" in rec
                else (rec.get("llm_response") or rec.get("response_text") or rec.get("output"))
            )
            response_text = str(raw_resp).strip() if raw_resp is not None and str(raw_resp).strip() else None

            raw_rep = rec.get("Representations") or rec.get("representation") or file_meta["representation"]
            representation = _canonicalize_representation(str(raw_rep))
            prompt_type = str(rec.get("Prompt_Type") or rec.get("prompt_type") or file_meta["prompt_type"])

            raw_temp = rec.get("Temperature") if rec.get("Temperature") is not None else file_meta["temperature"]
            temp_val, temp_label = (
                _normalize_temp_label(str(raw_temp))
                if raw_temp is not None
                else (file_meta["temperature"], file_meta["temperature_label"])
            )

            rows.append(
                _build_evaluated_row(
                    source_file=path.name,
                    line_number=rec["_line_number"],
                    model_name=model_name,
                    question=question,
                    kg_label=kg_label,
                    expected_str=expected_str,
                    expected_set=expected_set,
                    num_bridges=num_bridges,
                    cq_complexity=cq_complexity,
                    representation=representation,
                    prompt_type=prompt_type,
                    temperature=temp_val,
                    temperature_label=temp_label,
                    response_text=response_text,
                    is_multi=is_multi,
                )
            )

    return rows


def load_proprietary_model_records(
    model_name: str,
    question_to_meta: Dict[str, List[Dict[str, Any]]],
    is_multi: bool,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    folder_name = PROPRIETARY_MODEL_DIR_MAP.get(model_name)
    if not folder_name:
        print(f"  [WARN] Unconfigured proprietary model: '{model_name}'")
        return rows

    bridge_subdir = PROPRIETARY_MULTI_SUBDIR if is_multi else PROPRIETARY_SINGLE_SUBDIR
    target_dir = RESULTS_DIR / folder_name / "jsonl" / bridge_subdir
    if not target_dir.is_dir():
        print(f"  [WARN] Proprietary bridge directory not found: {target_dir}")
        return rows

    matched_files = sorted(glob.glob(str(target_dir / "*.jsonl")))
    if not matched_files:
        print(f"  [WARN] No JSONL files found in {target_dir}")
        return rows

    occurrence_counts: Dict[str, int] = defaultdict(int)

    for path_str in matched_files:
        path = Path(path_str)
        print(f"  [INFO] Loading proprietary JSONL ({model_name}): {path}")
        for rec in iter_jsonl(path):
            request_key = str(rec.get("key", "") or "")
            key_meta = parse_proprietary_key(request_key)

            question = (
                key_meta["question_from_key"]
                or get_competency_question_from_request(rec)
                or str(rec.get("question") or "")
            )
            q_norm = normalize_text(question)
            cq_meta = resolve_question_meta(
                q_norm,
                question_to_meta,
                occurrence_counts,
                is_multi=is_multi,
                occurrence_key=request_key if not is_multi else None,
            )

            if not cq_meta:
                continue

            response_text = get_candidate_text(rec)
            if response_text is None and any(k in rec for k in ("llm_response", "response_text", "got")):
                raw_fallback = rec.get("llm_response") or rec.get("response_text") or rec.get("got")
                response_text = str(raw_fallback).strip() if raw_fallback is not None and str(raw_fallback).strip() else None

            expected_str = cq_meta["expected_str"]
            expected_set = cq_meta["expected_set"]
            kg_label = expected_str if is_multi else expected_single_class(expected_str)

            rows.append(
                _build_evaluated_row(
                    source_file=path.name,
                    line_number=rec["_line_number"],
                    model_name=model_name,
                    question=question,
                    kg_label=kg_label,
                    expected_str=expected_str,
                    expected_set=expected_set,
                    num_bridges=cq_meta["num_bridges"],
                    cq_complexity=cq_meta["cq_complexity"],
                    representation=key_meta["representation"],
                    prompt_type=key_meta["prompt_type"],
                    temperature=key_meta["temperature"],
                    temperature_label=key_meta["temperature_label"],
                    response_text=response_text,
                    is_multi=is_multi,
                )
            )

    return rows


# ==============================================================================
# ROW-LEVEL EXPORT & AGGREGATION COMPUTATIONS
# ==============================================================================
def save_row_results_csv(rows: List[Dict[str, Any]], output_csv: Path, is_multi: bool) -> None:
    fieldnames = MULTI_ROW_FIELDS if is_multi else SINGLE_ROW_FIELDS
    with open(output_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [SUCCESS] Saved row-level CSV ({len(rows)} rows): {output_csv}")


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _harmonic_mean(precision: float, recall: float) -> float:
    return _safe_div(2.0 * precision * recall, precision + recall)


def compute_single_class_metrics(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    total = len(rows)
    metrics: List[Dict[str, Any]] = []

    for cls in SINGLE_CLASSES:
        tp = sum(1 for r in rows if r["expected_class"] == cls and r["predicted_class"] == cls)
        fp = sum(1 for r in rows if r["expected_class"] != cls and r["predicted_class"] == cls)
        fn = sum(1 for r in rows if r["expected_class"] == cls and r["predicted_class"] != cls)
        tn = total - tp - fp - fn
        support = sum(1 for r in rows if r["expected_class"] == cls)
        predicted_count = sum(1 for r in rows if r["predicted_class"] == cls)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _harmonic_mean(precision, recall)

        metrics.append(
            {
                "class": cls,
                "support": support,
                "predicted_count": predicted_count,
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1": round(f1, 4),
            }
        )

    return metrics


def compute_single_rejection_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    tp = sum(1 for r in rows if r["expected_class"] == NO_KG_CLASS and r["predicted_class"] == NO_KG_CLASS)
    fp = sum(1 for r in rows if r["expected_class"] != NO_KG_CLASS and r["predicted_class"] == NO_KG_CLASS)
    fn = sum(1 for r in rows if r["expected_class"] == NO_KG_CLASS and r["predicted_class"] != NO_KG_CLASS)
    tn = sum(1 for r in rows if r["expected_class"] != NO_KG_CLASS and r["predicted_class"] != NO_KG_CLASS)

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    false_rejection_rate = _safe_div(fp, fp + tn)
    false_acceptance_rate = _safe_div(fn, fn + tp)

    return {
        "task": "no_kg_vs_answerable",
        "n_records": len(rows),
        "TP_correct_rejection": tp,
        "FP_false_rejection": fp,
        "TN_correct_acceptance": tn,
        "FN_false_acceptance": fn,
        "Rejection_Precision": round(precision, 4),
        "Rejection_Recall": round(recall, 4),
        "Rejection_F1": round(_harmonic_mean(precision, recall), 4),
        "Answerable_Specificity": round(specificity, 4),
        "False_Rejection_Rate": round(false_rejection_rate, 4),
        "False_Acceptance_Rate": round(false_acceptance_rate, 4),
    }


def summarize_single_multiclass(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    if not total:
        return {
            "n_records": 0,
            "Accuracy": 0,
            "Macro_Precision": 0,
            "Macro_Recall": 0,
            "Macro_F1": 0,
            "Weighted_Precision": 0,
            "Weighted_Recall": 0,
            "Weighted_F1": 0,
            "Invalid_Predictions": 0,
        }

    class_metrics = compute_single_class_metrics(rows)
    supported_class_metrics = [m for m in class_metrics if m["support"] > 0]
    accuracy = _safe_div(sum(r["exact_match"] for r in rows), total)
    macro_precision = _safe_div(sum(m["Precision"] for m in supported_class_metrics), len(supported_class_metrics))
    macro_recall = _safe_div(sum(m["Recall"] for m in supported_class_metrics), len(supported_class_metrics))
    macro_f1 = _safe_div(sum(m["F1"] for m in supported_class_metrics), len(supported_class_metrics))
    weighted_precision = _safe_div(sum(m["Precision"] * m["support"] for m in class_metrics), total)
    weighted_recall = _safe_div(sum(m["Recall"] * m["support"] for m in class_metrics), total)
    weighted_f1 = _safe_div(sum(m["F1"] * m["support"] for m in class_metrics), total)

    return {
        "n_records": total,
        "Accuracy": round(accuracy, 4),
        "Macro_Precision": round(macro_precision, 4),
        "Macro_Recall": round(macro_recall, 4),
        "Macro_F1": round(macro_f1, 4),
        "Weighted_Precision": round(weighted_precision, 4),
        "Weighted_Recall": round(weighted_recall, 4),
        "Weighted_F1": round(weighted_f1, 4),
        "Invalid_Predictions": sum(1 for r in rows if r["predicted_class"] == INVALID_PREDICTION_CLASS),
    }


def summarize_multi_bridge(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    if not total:
        return {
            "n_records": 0,
            "Exact_Match_Rate": 0,
            "Partial_Match_Rate": 0,
            "Complete_Mismatch_Rate": 0,
            "Avg_Precision (Successful Retrieval)": 0,
            "Avg_Recall (Target Hit Rate)": 0,
            "Avg_F1_Score": 0,
        }

    avg_exact = sum(r["exact_match"] for r in rows) / total
    avg_partial = sum(r["partial_match"] for r in rows) / total
    avg_mismatch = sum(r["complete_mismatch"] for r in rows) / total
    avg_precision = sum(r["precision_retrieval_rate"] for r in rows) / total
    avg_recall = sum(r["recall_hit_rate"] for r in rows) / total
    avg_f1 = sum(r["f1_score"] for r in rows) / total

    return {
        "n_records": total,
        "Exact_Match_Rate": round(avg_exact, 4),
        "Partial_Match_Rate": round(avg_partial, 4),
        "Complete_Mismatch_Rate": round(avg_mismatch, 4),
        "Avg_Precision (Successful Retrieval)": round(avg_precision, 4),
        "Avg_Recall (Target Hit Rate)": round(avg_recall, 4),
        "Avg_F1_Score": round(avg_f1, 4),
    }


def aggregate_evaluation_results(
    rows: List[Dict[str, Any]],
    output_jsonl: Optional[Path] = None,
    output_csv: Optional[Path] = None,
    is_multi: bool = False,
) -> List[Dict[str, Any]]:
    if is_multi:
        analysis_dimensions = [
            "model",
            "kg",
            "representation",
            "prompt_type",
            "temperature_label",
            "num_bridges",
        ]
        preferred = [
            "level",
            "dimensions",
            "model",
            "kg",
            "representation",
            "prompt_type",
            "temperature_label",
            "num_bridges",
            "n_records",
            "Exact_Match_Rate",
            "Partial_Match_Rate",
            "Complete_Mismatch_Rate",
            "Avg_Precision (Successful Retrieval)",
            "Avg_Recall (Target Hit Rate)",
            "Avg_F1_Score",
        ]
    else:
        analysis_dimensions = [
            "model",
            "kg",
            "cq_complexity",
            "representation",
            "prompt_type",
            "temperature_label",
        ]
        preferred = [
            "level",
            "dimensions",
            "model",
            "kg",
            "representation",
            "prompt_type",
            "temperature_label",
            "cq_complexity",
            "n_records",
            "Accuracy",
            "Macro_Precision",
            "Macro_Recall",
            "Macro_F1",
            "Weighted_Precision",
            "Weighted_Recall",
            "Weighted_F1",
            "Invalid_Predictions",
        ]

    levels = [
        ("__".join(dimensions), list(dimensions))
        for size in range(1, len(analysis_dimensions) + 1)
        for dimensions in combinations(analysis_dimensions, size)
    ]

    summaries: List[Dict[str, Any]] = []
    for level, dimensions in levels:
        grouped: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
        for row in rows:
            key = tuple(row.get(dim, "") for dim in dimensions)
            grouped[key].append(row)

        for group_key, group_rows in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0])):
            summary: Dict[str, Any] = {
                "level": level,
                "dimensions": "|".join(dimensions),
            }
            if is_multi:
                summary.update(summarize_multi_bridge(group_rows))
            else:
                summary.update(summarize_single_multiclass(group_rows))
            summary.update(dict(zip(dimensions, group_key)))
            summaries.append(summary)

    if output_jsonl:
        with open(output_jsonl, "w", encoding="utf-8") as handle:
            for summary in summaries:
                handle.write(json.dumps(summary, ensure_ascii=False) + "\n")
        print(f"  [SUCCESS] Saved summary JSONL: {output_jsonl}")

    if output_csv and summaries:
        fieldnames = sorted({field for summary in summaries for field in summary})
        ordered_fieldnames = preferred + [field for field in fieldnames if field not in preferred]
        with open(output_csv, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=ordered_fieldnames)
            writer.writeheader()
            writer.writerows(summaries)
        print(f"  [SUCCESS] Saved summary CSV: {output_csv}")

    return summaries


def run_bridge_pipeline(
    local_models: List[str],
    proprietary_models: List[str],
    question_to_meta: Dict[str, List[Dict[str, Any]]],
    output_dir: Path,
    is_multi: bool,
    generate_row_results: bool = GENERATE_ROW_RESULTS,
    generate_summaries: bool = GENERATE_SUMMARIES,
) -> List[Dict[str, Any]]:
    bridge_label = "MULTI-BRIDGE" if is_multi else "SINGLE-BRIDGE"
    print(f"\n---> [START] Processing {bridge_label} Records <---")

    all_rows: List[Dict[str, Any]] = []
    for model_name in local_models:
        all_rows.extend(load_local_model_records(model_name, question_to_meta, is_multi=is_multi))
    for model_name in proprietary_models:
        all_rows.extend(load_proprietary_model_records(model_name, question_to_meta, is_multi=is_multi))

    if not all_rows:
        print(f"  [WARN] No {bridge_label} records loaded across models. Skipping.")
        return []

    prefix = "kg_sel_multi_bridge" if is_multi else "kg_sel_single_bridge"

    # 1. Isolated Row-Level CSV Output
    if generate_row_results:
        row_csv = output_dir / f"{prefix}_row_results.csv"
        save_row_results_csv(all_rows, row_csv, is_multi=is_multi)

    # 2. Isolated Summary / Class / Rejection Outputs
    summaries: List[Dict[str, Any]] = []
    if generate_summaries:
        print(f"  [INFO] Aggregating {len(all_rows)} {bridge_label} records into summaries...")
        master_jsonl = output_dir / f"{prefix}_cross_model_summary.jsonl"
        master_csv = output_dir / f"{prefix}_cross_model_summary.csv"

        summaries = aggregate_evaluation_results(
            all_rows,
            output_jsonl=master_jsonl,
            output_csv=master_csv,
            is_multi=is_multi,
        )

        if not is_multi:
            class_csv = output_dir / "kg_sel_single_bridge_class_metrics.csv"
            rejection_csv = output_dir / "kg_sel_single_bridge_rejection_metrics.csv"

            with open(class_csv, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "class",
                        "support",
                        "predicted_count",
                        "TP",
                        "FP",
                        "TN",
                        "FN",
                        "Precision",
                        "Recall",
                        "F1",
                    ],
                )
                writer.writeheader()
                writer.writerows(compute_single_class_metrics(all_rows))
            print(f"  [SUCCESS] Saved single-bridge class metrics CSV: {class_csv}")

            with open(rejection_csv, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "task",
                        "n_records",
                        "TP_correct_rejection",
                        "FP_false_rejection",
                        "TN_correct_acceptance",
                        "FN_false_acceptance",
                        "Rejection_Precision",
                        "Rejection_Recall",
                        "Rejection_F1",
                        "Answerable_Specificity",
                        "False_Rejection_Rate",
                        "False_Acceptance_Rate",
                    ],
                )
                writer.writeheader()
                writer.writerows([compute_single_rejection_metrics(all_rows)])
            print(f"  [SUCCESS] Saved single-bridge rejection metrics CSV: {rejection_csv}")

    print(f"  [SUCCESS] {bridge_label} processing complete.")
    return summaries


def run_pipeline(
    local_models: List[str] = LOCAL_MODELS,
    proprietary_models: List[str] = PROPRIETARY_MODELS,
    output_dir: Path = OUTPUT_DIR,
    run_single: bool = RUN_SINGLE_BRIDGE,
    run_multi: bool = RUN_MULTI_BRIDGE,
    generate_row_results: bool = GENERATE_ROW_RESULTS,
    generate_summaries: bool = GENERATE_SUMMARIES,
) -> None:
    print("\n============================================================")
    print("  INITIALIZING KG-SELECTION PIPELINE")
    print(f"  Results Dir:          {RESULTS_DIR}")
    print(f"  Output Dir:           {output_dir}")
    print(f"  CQs Dir:              {CQS_DIR}")
    print(f"  Generate Row Results: {generate_row_results}")
    print(f"  Generate Summaries:   {generate_summaries}")
    print("============================================================")

    if not generate_row_results and not generate_summaries:
        print("  [WARN] Both GENERATE_ROW_RESULTS and GENERATE_SUMMARIES are False. Nothing to write.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    question_to_meta = build_cq_ground_truth_map(CQS_DIR)

    if run_single:
        run_bridge_pipeline(
            local_models=local_models,
            proprietary_models=proprietary_models,
            question_to_meta=question_to_meta,
            output_dir=output_dir,
            is_multi=False,
            generate_row_results=generate_row_results,
            generate_summaries=generate_summaries,
        )

    if run_multi:
        run_bridge_pipeline(
            local_models=local_models,
            proprietary_models=proprietary_models,
            question_to_meta=question_to_meta,
            output_dir=output_dir,
            is_multi=True,
            generate_row_results=generate_row_results,
            generate_summaries=generate_summaries,
        )

    print("\n============================================================")
    print("  ALL REQUESTED OPERATIONS COMPLETE")
    print("============================================================\n")


# ==============================================================================
# ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    run_pipeline()