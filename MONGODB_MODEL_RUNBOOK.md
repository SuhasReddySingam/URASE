# MongoDB Query Model Runbook

This guide covers preparing data, training the schema linker and SAR retriever, running inference, and checking the output for the MongoDB branch.

## 1. What The Model Does

The inference flow takes a natural-language question, a MongoDB collection/field description, selected relevant fields, and retrieved MongoDB examples. It asks the LLM for a read-only MongoDB aggregation pipeline and writes the result as JSON Lines to `log/predicted_mongodb.jsonl`.

The application does not connect to MongoDB and does not execute predictions. It only checks the JSON structure and rejects unsupported or write-capable aggregation stages. The user can inspect and run a generated query independently.

`main.py` currently reads fixed paths:

- Input questions and schema context: `data_with_sk.json`
- Retrieved examples: `retrieval_results.json`
- Output: `log/predicted_mongodb.jsonl`

Change the constants near the top of `main.py` if you want different paths.

## 2. Data Sources And Readiness

The repository's checked-in datasets and checkpoints are SQL-based. The Spider, BIRD, BEAVER, and Spider 2.0 resources listed in `README.md` are not MongoDB query labels and should not be converted by string substitution. The following public datasets already contain natural-language/MongoDB-query pairs.

### Recommended: AptMQL-Bench

- [Hugging Face dataset and database files](https://huggingface.co/datasets/MongoDB/AptMQL-Bench)
- [AptMQL-Bench paper](https://arxiv.org/abs/2610.02770)
- 3,186 examples: 1,762 `train` and 1,424 `dev`, spanning 10 train and 11 dev databases.
- Each JSONL row includes a natural-language `question`, MongoDB evidence, and an `MQL` object with `collection` and `aggregation_pipeline`. It also provides MongoDB database dumps and per-collection field descriptions.
- License: CC BY-SA 4.0. Review the license terms and preserve attribution when using or redistributing the dataset.

Download the dataset repository (database dumps use Git LFS):

```bash
brew install git-lfs
git lfs install
git clone https://huggingface.co/datasets/MongoDB/AptMQL-Bench
```

Use only the `train` split to build `mongo_sar_stage1.json` and `mongo_sar_stage2.json`; keep `dev` out of SAR's retrieval corpus and use it for held-out evaluation. Convert each target to this project's key names:

```python
mongo_query = {
    "collection": example["MQL"]["collection"],
    "pipeline": example["MQL"]["aggregation_pipeline"],
}
```

Build `mongo_schema` from the supplied collection descriptions, using `collections` plus a `fields` mapping as shown below. The repo's current validator accepts a defined set of read-only pipeline stages; run the structure checks in Section 8 and filter or deliberately extend that allowlist if a dataset query uses an unsupported stage. AptMQL-Bench is the best first choice because its MongoDB-native schemas and pipelines align with this project's collection-plus-aggregation output.

### Optional External Test: MongoDB NL-to-mongosh

- [Hugging Face benchmark, CSV files, database files, and results](https://huggingface.co/datasets/mongodb-eai/natural-language-to-mongosh)
- Contains 766 labeled cases across 8 MongoDB sample databases. The flat CSV fields include `input.databaseName`, `input.nlQuery`, and `expected.dbQuery`; it also includes database files and reference results.
- License: Apache-2.0.
- The dataset has one `train` split, not an official train/dev/test partition. Treat it as an external evaluation corpus or create your own held-out split; do not train on the rows used for final testing.
- `expected.dbQuery` is mongosh code, not this repo's JSON `{collection, pipeline}` object. Some cases use `find`, chained methods, or multiple shell statements, so convert only cases you can normalize correctly. Do not pass these strings directly to the current JSON parser.

MongoDB's [Atlas sample datasets](https://www.mongodb.com/docs/atlas/sample-data/) are also useful for data-only practice, but they do not themselves contain natural-language/query labels.

Keep a held-out test set split by question and, where possible, by database/domain. Do not place test questions or their target pipelines in the SAR retrieval corpus.

### MongoDB Schema Format

Both SAR training and inference accept this schema shape. Fields can include nested dot paths such as `address.city`.

```json
{
  "collections": ["users"],
  "fields": {
    "users": ["name", "status", "address.city"]
  }
}
```

The relevant-field links passed to the generator should identify exact collection/field paths, for example:

```json
["users.status", "users.name"]
```

### SAR Training Example

Create a JSON array for Stage 1 at `data/mongo_sar_stage1.json`. The MongoDB target can be a JSON object; training serializes objects as JSON text.

```json
[
  {
    "question": "List active users by name",
    "mongo_schema": {
      "collections": ["users"],
      "fields": {"users": ["name", "status"]}
    },
    "mongo_query": {
      "collection": "users",
      "pipeline": [
        {"$match": {"status": "active"}},
        {"$project": {"_id": 0, "name": 1}}
      ]
    }
  }
]
```

Stage 2 data at `data/mongo_sar_stage2.json` uses the same fields and adds `similar`, a list of related training examples with `question`, `mongo_query`, and `mongo_schema`:

```json
[
  {
    "question": "Count active users",
    "mongo_schema": {
      "collections": ["users"],
      "fields": {"users": ["status"]}
    },
    "mongo_query": {
      "collection": "users",
      "pipeline": [
        {"$match": {"status": "active"}},
        {"$count": "count"}
      ]
    },
    "similar": [
      {
        "question": "Count inactive users",
        "mongo_schema": {
          "collections": ["users"],
          "fields": {"users": ["status"]}
        },
        "mongo_query": {
          "collection": "users",
          "pipeline": [
            {"$match": {"status": "inactive"}},
            {"$count": "count"}
          ]
        }
      }
    ]
  }
]
```

The SAR trainer makes an internal 90/10 train/validation split. Provide enough varied examples for both splits; the one-example snippets above only show the format.

### SchemaLinker Training Example

`SchemaLinker_train/train_SchemaLinker_CoT_finetune.py` expects examples with `question`, `database`, `think`, and `answer`. Put the MongoDB collection/field description in `database`. The answer should end with the exact selected collection/field paths in square brackets, following the parser convention, such as `The key fields are [users.status, users.name]`.

The inference script accepts `mongo_schema` or the legacy `database` field, plus `question` and `evidence`.

### Generator Input And Retrieved Examples

Each row in `data_with_sk.json` should include `question`, `mongo_schema`, and preferably `mongo_schema_links`. The generator also accepts the existing `schema_links` field or SchemaLinker's `schema_links_pred` field as a fallback.

Each corresponding entry in `retrieval_results.json` should contain `top_k_matches`. Each match needs `rag_text` (or `question`) and `rag_mongo_query`, where the query is the JSON object shown above. SQL-only `rag_sql` examples are deliberately ignored.

Example test row:

```json
{
  "question": "List active users",
  "mongo_schema": {
    "collections": ["users"],
    "fields": {"users": ["name", "status"]}
  },
  "mongo_schema_links": ["users.status", "users.name"]
}
```

## 3. Environment

Use an environment compatible with the models and dependencies. `requirements.txt` pins CUDA 12.8 PyTorch builds, so a compatible Linux/CUDA machine is the simplest setup for training. On macOS, install a platform-compatible PyTorch build instead of assuming the CUDA-pinned requirements file will install unchanged. The main inference path also requires pandas, OpenAI's Python client, and `retrying`; SAR training/retrieval requires PyTorch, FlagEmbedding, NumPy, scikit-learn, and tqdm.

On a compatible CUDA 12.8 Linux environment, install the pinned dependencies with:

```bash
python -m pip install -r requirements.txt
```

On macOS, first install a PyTorch build compatible with the selected Python/macOS version, then install the project packages needed by this path:

```bash
python -m pip install pandas openai retrying numpy scikit-learn tqdm FlagEmbedding==1.3.4 matplotlib accelerate transformers modelscope peft
```

The SAR retrieval module imports `FlagEmbedding` before parsing command-line arguments, so even its `--help` invocation requires the package to be installed.

The embedding model default used by SAR training is `BAAI/bge-large-en-v1.5` (1024 dimensions). The model may need to be downloaded from its model hub the first time it is used.

For LLM generation, `llm.py` creates an OpenAI client from the environment. Set the key in your shell; do not put it in a source file:

```bash
export OPENAI_API_KEY="your-key"
```

## 4. Train SAR

Run from the repository root. Override the trainer's default absolute data paths and model paths with CLI arguments:

```bash
python SAR_train/train_SAR.py \
  --stage1_data data/mongo_sar_stage1.json \
  --stage2_data data/mongo_sar_stage2.json \
  --flag_model_path BAAI/bge-large-en-v1.5 \
  --stage1_model_path SAR_train/SAR/models/mongo_schema_aware.pth \
  --stage2_model_path SAR_train/SAR/models/mongo_contrastive.pth \
  --stage1_embeddings SAR_train/embeddings/mongo_stage1.pt \
  --stage2_embeddings SAR_train/embeddings/mongo_stage2.pt \
  --output_dir SAR_train/training_plots/mongo \
  --log_dir SAR_train/logs/mongo \
  --device cuda
```

On a CPU-only machine, use `--device cpu`; training will be slower. Defaults are 20 Stage 1 epochs, 15 Stage 2 epochs, batch size 8, and early stopping patience 5. Adjust them for the dataset and hardware.

The best checkpoints are saved to the two `--stage*_model_path` locations. Final checkpoints are also written with `_final` appended before `.pth`. SAR inference loads checkpoints containing `model_state_dict`, which these training outputs provide.

## 5. Fine-Tune And Run SchemaLinker

The included full fine-tuning script is `SchemaLinker_train/train_SchemaLinker_CoT_finetune.py`. It currently has hard-coded placeholder values for `local_model_path`, `local_dataset_path_train`, and `output_dir`. Edit those three values to point to a compatible causal language model, your Mongo-labelled SchemaLinker dataset, and a writable output directory. The script uses a 90/10 split, 3 epochs, BF16, and full fine-tuning; use hardware that can support the model and these settings. Then run:

```bash
python SchemaLinker_train/train_SchemaLinker_CoT_finetune.py
```

The trainer's dataset reader requires `question`, `database`, `think`, and `answer`. Keep the final key-field list in `answer` consistent with the square-bracket format expected by `use_SchemaLinker.py`.

Before running SchemaLinker inference, edit `model_name` and the input/output paths near the top and bottom of `use_SchemaLinker.py`. The input rows need `question`, `evidence`, and either `mongo_schema` or `database`. It writes predicted links to `schema_links_pred`. Run:

```bash
python use_SchemaLinker.py
```

The script loads the model at import/startup and currently uses hard-coded paths; it does not expose CLI arguments.

## 6. Run SAR Retrieval

Prepare a supervised Mongo corpus containing `question`, `mongo_schema`, and `mongo_query`, plus a test JSON array containing `question` and `mongo_schema`. `SAR_use.py` defaults to the `mongo_query` target field. Its CLI is available as `main()`, but the file's direct `__main__` block currently calls a hard-coded example instead of that CLI. Invoke the CLI function explicitly from the repository root:

```bash
python -c 'from SAR_use import main; main()' \
  --stage1_model SAR_train/SAR/models/mongo_schema_aware.pth \
  --stage2_model SAR_train/SAR/models/mongo_contrastive.pth \
  --flag_model BAAI/bge-large-en-v1.5 \
  --supervised_data data/mongo_sar_stage1.json \
  --test_file data/mongo_test.json \
  --output_file retrieval_results.json \
  --query_key mongo_query \
  --device cuda
```

Use `--device cpu` if CUDA is unavailable. The output contains one result per test row, including `top_k_matches` with `rag_text`, `rag_mongo_query`, and similarity scores. The cache key includes the query field, so Mongo targets do not reuse the old SQL-target cache.

## 7. Run MongoDB Query Inference

Make sure `data_with_sk.json` and `retrieval_results.json` have matching row order and length. Set `OPENAI_API_KEY`, then run from the repository root:

```bash
python main.py --gpt gpt-4.1-mini --n 3
```

`--n` controls the number of candidate responses requested. The first candidate that parses as a valid supported MongoDB aggregation JSON object is selected. No MongoDB connection string is needed.

The output file is append-only and resume logic skips as many input rows as there are existing output lines. Before starting a fresh run, archive the prior output or change `OUTPUT_FILE` in `main.py`. A failed generation is written as JSON `null`; investigate those rows rather than treating them as valid queries.

## 8. Test The Pipeline

### Syntax And Structural Checks

From the repository root:

```bash
python -m py_compile main.py mongo_query.py SAR_use.py SAR_train/train_SAR.py use_SchemaLinker.py
```

Test that a supported pipeline parses and a write stage is rejected:

```bash
python -c 'import json; from mongo_query import parse_mongo_query; good={"collection":"users","pipeline":[{"$match":{"status":"active"}}]}; assert parse_mongo_query(json.dumps(good)) == good; bad={"collection":"users","pipeline":[{"$out":"backup"}]}; assert parse_mongo_query(json.dumps(bad)) is None; print("Mongo query structure checks passed")'
```

Validate a completed JSONL output file:

```bash
python -c 'import json; from mongo_query import is_valid_mongo_query; path="log/predicted_mongodb.jsonl"; rows=[json.loads(line) for line in open(path, encoding="utf-8")]; assert all(row is None or is_valid_mongo_query(row) for row in rows); print(f"Checked {len(rows)} output rows")'
```

### Semantic Checks

There is no MongoDB execution evaluator in this repository. `src/evaluation.py` and `run_evaluation.sh` are SQL/SQLite evaluation tools and do not test MongoDB pipelines. Use a held-out set and compare generated query structure with annotated targets, then have an authorized user run selected predictions against a non-production MongoDB test database and compare results with expected outputs. That manual database check is separate from model inference.

Review errors by category: wrong collection, wrong/nested field path, omitted filter, incorrect aggregation stage/order, and output projection. Keep test examples out of the retrieval corpus to avoid inflating scores through example leakage.

## 9. Common Issues

- **No retrieved examples:** Ensure matches contain `rag_mongo_query`; legacy `rag_sql` values are intentionally skipped.
- **SAR says a target is missing:** Ensure every supervised row has the field named by `--query_key` (default `mongo_query`).
- **Schema links are empty or table-shaped:** Supply a Mongo collection schema and exact `collection.field` links; SQL table/column checkpoints may not generalize.
- **OpenAI authentication failure:** Export `OPENAI_API_KEY` in the same shell that runs `main.py`.
- **Unexpected inference rows skipped:** `main.py` resumes based on existing JSONL line count; archive the previous output before a fresh run.
- **Model load/checkpoint mismatch:** Use the Stage 1 and Stage 2 checkpoints produced by the same SAR architecture/configuration, and pass their exact paths to SAR retrieval.
