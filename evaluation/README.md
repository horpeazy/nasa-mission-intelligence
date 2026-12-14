# NASA RAG evaluation

The benchmark uses reviewed questions and evidence IDs from the collection. A
candidate produced from chat usage is **not** a reference answer until its
question, answer and source evidence have been checked.

## 1. Run the reviewed baseline

Set `OPENAI_API_KEY` and, if needed, `OPENAI_BASE_URL` in your shell. The default
`test_questions.json` contains six reviewed questions across Apollo 11, Apollo
13, and Challenger: timeline, overview, crew, emergency, technical, and disaster
analysis. Its reference chunk IDs match the current
`chroma_db_openai/nasa_space_missions_text` collection. Recheck and remap the
IDs after rechunking or replacing that collection. The earlier three-case
`reviewed_cases.jsonl` remains available with `--cases`.
For a readable list of those questions and expected response summaries, see
`evaluation/evaluation_dataset.txt`. The benchmark loads the structured JSON
file so it can use the question categories and reference chunk IDs.

```sh
python evaluation_pipeline.py benchmark
```

This runs the real retriever and computes Hit@3, Precision@3, Recall@3 and MRR.
The report goes to `evaluation/results/baseline.json`. For RAGAS retrieval
judging, add `--ragas`. For generation, answer relevance and faithfulness, add
`--generate` (which also enables RAGAS retrieval judging). These options make
additional API calls. Use `--top-k N` to compare retrieval depths; keep the
other settings fixed when comparing two strategies.

Use `--strategy semantic`, `rewrite`, `rerank`, or `hybrid` to compare the
retrieval stages. `semantic` is the original embedding search. `rewrite`
rephrases the question for search. `rerank` adds a model pass over a larger
semantic candidate set. `hybrid` also builds a local BM25 keyword index from
the collection, fuses keyword and semantic candidates, then reranks them.
The chat sidebar offers the same strategies. The keyword index is built on
first use and refreshed when the collection count changes or after five
minutes. Use separate `--output` paths for each strategy so reports do not
overwrite one another. Rewriting and reranking make additional model calls;
the hybrid strategy also spends time building its keyword index on first use.

```sh
python evaluation_pipeline.py benchmark --strategy semantic --output evaluation/results/semantic.json
python evaluation_pipeline.py benchmark --strategy rewrite --output evaluation/results/rewrite.json
python evaluation_pipeline.py benchmark --strategy rerank --output evaluation/results/rerank.json
python evaluation_pipeline.py benchmark --strategy hybrid --output evaluation/results/hybrid.json
```

The report includes each question's ranked IDs, retrieved text, scores and
errors. Check `scored_count` and `error_count` before trusting averages.
The installed RAGAS version names its response-relevancy metric
`AnswerRelevancy`; reports expose it as `answer_relevancy`, alongside
`faithfulness`, context relevance, and optional context precision/recall.
Answers cite numbered retrieved sources such as `[1]`; chat displays the
corresponding source path and stored chunk ID. Duplicate passage text is removed
before context construction, preserving the highest-ranked copy.

## Guarded chat and benchmark

The chat now checks whether retrieved chunks contain enough evidence before
generating an answer. If they do not, it tries one alternate query with hybrid
retrieval. It then checks whether the answer addresses the question and is
supported by those chunks. A failed answer gets one revision using the judge's
feedback. If either stage still fails, chat returns a clear inability-to-verify
message instead of showing an unsupported answer. Judge/API errors stop the
request rather than approving an unchecked answer. These checks add model calls
and latency; the LLM judge can make mistakes, so use reviewed cases to monitor
false acceptances and false rejections.

The normal benchmark measures raw retrieval and, with `--generate`, raw answer
generation. Add `--guarded --generate` to replay the same checks and retries as
chat, using a separate output file:

```sh
python evaluation_pipeline.py benchmark --strategy hybrid --generate --guarded --output evaluation/results/hybrid-guarded.json
```

The report records the final retrieved IDs, workflow status, and retry counts.
`answer_guard_pass` is 1 when the LLM checks accepted the answer and 0 for an
abstention. Only
accepted answers receive answer relevance and faithfulness scores; use
`metric_counts` to see how many cases contributed to each average.

## 2. Collect real-use candidates

Set `RAG_EVAL_CAPTURE=1` before starting `streamlit run chat.py`. Capture adds
no extra chat controls. Each completed exchange is appended to the local
`evaluation/interactions.jsonl` file with the question, answer, retrieved IDs,
retrieved text, collection, model, final workflow status, and retry counts. No
API key is written. Do not share this
file without reviewing its contents; questions may contain private text. Leave
capture disabled when you do not want to store interactions.

```sh
python evaluation_pipeline.py triage --judge
```

The RAGAS critic flags low context relevance, answer relevance or faithfulness
(default threshold: 0.6). `triage` without `--judge` still flags interactions
with no retrieved context or explicit negative feedback if present in an
imported interaction file. Flagged rows go to `evaluation/candidates.jsonl`.
Failed checks and successful retries are also flagged for review. The critic
does not judge an inability-to-verify message as if it were a factual answer.
The live chat evaluates each factual answer automatically and shows its RAGAS
scores in the sidebar. When the workflow abstains, the sidebar marks evaluation
not applicable. Live judging adds model calls, latency, and cost; API failures
are reported as evaluation errors.

## 3. Review and promote

For each candidate, inspect the NASA source documents and decide whether the
problem is retrieval, generation, missing source material or an unsupported
question. Write a checked `reference_answer`, identify all necessary
`reference_ids` in the current Chroma collection, and add a new row with a
unique `id`, mission, category and `status: "reviewed"` to `test_questions.json`.
Keep the original
interaction separate. The benchmark rejects unreviewed rows and missing
reference IDs. If document chunking changes, recheck the IDs before comparison.

The critic provides a review signal; the checked source evidence supplies the
ground truth. Keep some reviewed questions aside as a holdout set when tuning
retrieval.
