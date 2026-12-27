import pandas as pd
import torch
from arg import main_args
import os
from llm import LLM_generation
import json
import time
import logging
from mongo_query import extract_mongo_examples, parse_mongo_query
# Use local LLM
# from llm_local import ModelInterface


# qwen_model = ModelInterface()

generation_prompt = '''
You translate natural-language questions into MongoDB aggregation queries.
Use only the supplied collection structure, relevant fields, and examples.
Return exactly one JSON object with this shape:
{"collection": "collection_name", "pipeline": [{"$match": {}}]}
The pipeline must be read-only. Do not use $out, $merge, $where, $function, or $accumulator.
Do not execute the query, explain it, or include Markdown fences.
'''

args = main_args()
DATASET = f"./data_with_sk.json"
OUTPUT_FILE = "log/predicted_mongodb.jsonl"
SIMILAR_FILE = "retrieval_results.json"

def load_data(DATASET):
    return pd.read_json(DATASET)

def _format_context(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return str(value or "")


def prompt_maker(question, database, schema_links_pred, retrieved_examples):
    example_text = "\n\n".join(
        "Question: {question}\nMongoDB query: {query}".format(
            question=example["question"],
            query=json.dumps(example["mongo_query"], ensure_ascii=False, indent=2),
        )
        for example in retrieved_examples
    ) or "No MongoDB query examples were retrieved."

    return (
        f"### User question:\n{question}\n\n"
        f"### Database and collection structure:\n{_format_context(database)}\n\n"
        f"### Relevant collections and fields:\n{_format_context(schema_links_pred)}\n\n"
        f"### Retrieved MongoDB examples:\n{example_text}"
    )


def generate_mongo_query(
    question,
    database,
    schema_links,
    top_k_matches,
    max_retries=3,
    retry_delay=3,
):
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    retrieved_examples = extract_mongo_examples(top_k_matches)
    prompt = prompt_maker(question, database, schema_links, retrieved_examples)

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Attempt {attempt}: Generating MongoDB query...")
            responses = LLM_generation(generation_prompt, prompt, args.n)
            for response in responses:
                query = parse_mongo_query(response)
                if query is not None:
                    logger.info("Selected a structurally valid MongoDB query")
                    return query

            logger.warning(f"Attempt {attempt}: No valid MongoDB query returned")
        except Exception as exc:
            logger.error(f"Attempt {attempt}: MongoDB generation failed: {exc}")

        if attempt < max_retries:
            time.sleep(retry_delay)

    logger.error("All attempts exhausted. No valid MongoDB query generated.")
    return None


def file_exists(file_path):
    return os.path.isfile(file_path)


if __name__ == '__main__':
    val_df = load_data(DATASET)
    with open(SIMILAR_FILE, 'r', encoding='utf-8') as f:
        examples = json.load(f)

    print(f"Number of data samples {val_df.shape[0]}")
    RESULT = []
    index = 0

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    if file_exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r') as f:
            line_count = sum(1 for line in f)
    else:
        line_count = 0
    
    for index, row in val_df.iterrows():
        if index < line_count:
            continue
            
        print(f"-------------------------------------------index is {index}-------------------------------------------")
        question = row['question']
        database = row.get('mongo_schema', row.get('database', ''))
        schema_links = row.get(
            'mongo_schema_links',
            row.get('schema_links', row.get('schema_links_pred', [])),
        )
        top_k_matches = examples[index].get('top_k_matches', [])

        mongo_query = generate_mongo_query(question, database, schema_links, top_k_matches)
        RESULT.append(mongo_query)

        if (index + 1) % 5 == 0 or index == len(val_df) - 1:
            with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
                for query in RESULT:
                    f.write(json.dumps(query, ensure_ascii=False, separators=(',', ':')) + '\n')
            RESULT = []

        print(f"Generated MongoDB query: {mongo_query}")
        print(f"Completed {index + 1}/{len(val_df)} samples")