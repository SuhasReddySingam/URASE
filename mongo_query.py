import json
import re
from typing import Any, Dict, List, Optional


# Restrict generated pipelines to read-only aggregation stages.
ALLOWED_PIPELINE_STAGES = {
    "$addFields",
    "$bucket",
    "$bucketAuto",
    "$count",
    "$facet",
    "$fill",
    "$geoNear",
    "$graphLookup",
    "$group",
    "$limit",
    "$lookup",
    "$match",
    "$project",
    "$redact",
    "$replaceRoot",
    "$replaceWith",
    "$sample",
    "$set",
    "$skip",
    "$sort",
    "$sortByCount",
    "$unwind",
    "$unionWith",
}

FORBIDDEN_OPERATORS = {"$accumulator", "$function", "$merge", "$out", "$where"}
QUERY_KEYS = ("rag_mongo_query", "mongo_query", "rag_query", "query")


def _contains_forbidden_operator(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            key in FORBIDDEN_OPERATORS or _contains_forbidden_operator(child)
            for key, child in value.items()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_operator(child) for child in value)
    return False


def is_valid_mongo_query(query: Any) -> bool:
    if not isinstance(query, dict) or set(query) != {"collection", "pipeline"}:
        return False

    collection = query["collection"]
    pipeline = query["pipeline"]
    if not isinstance(collection, str) or not collection.strip():
        return False
    if not isinstance(pipeline, list) or not pipeline:
        return False

    for stage in pipeline:
        if not isinstance(stage, dict) or len(stage) != 1:
            return False
        stage_name = next(iter(stage))
        if stage_name not in ALLOWED_PIPELINE_STAGES:
            return False
        if _contains_forbidden_operator(stage):
            return False

    return True


def parse_mongo_query(response: str) -> Optional[Dict[str, Any]]:
    if not isinstance(response, str):
        return None

    text = response.strip()
    code_block = re.search(r"```(?:json)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
    if code_block:
        text = code_block.group(1).strip()

    try:
        query = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return None

    return query if is_valid_mongo_query(query) else None


def extract_mongo_examples(matches: Any) -> List[Dict[str, Any]]:
    examples = []
    if not isinstance(matches, list):
        return examples

    for match in matches:
        if not isinstance(match, dict):
            continue

        question = match.get("rag_question") or match.get("rag_text") or match.get("question")
        raw_query = next((match[key] for key in QUERY_KEYS if key in match), None)
        query = raw_query if isinstance(raw_query, dict) else parse_mongo_query(raw_query)
        if question and is_valid_mongo_query(query):
            examples.append({"question": question, "mongo_query": query})

    return examples