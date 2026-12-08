# Construct MMSAQA questions

Build questions from the English Wikipedia article dump and Wikidata entity dump. The linear constructor samples three hops backward from an answer. In solving order, the supported patterns are `VVV`, `TVV` and `VTV`, where `V` requires visual evidence and `T` requires a relation supported by article passages. The branch constructor selects two public anchors whose visually grounded candidate sets intersect at the same answer. Both produce English questions with no supplied image.

## Download and prepare

Run these commands from this directory on Linux or macOS with Python 3.10+.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p dumps
curl -fL --retry 3 -C - -o dumps/enwiki-pages-articles.xml.bz2 \
  https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2
curl -fL --retry 3 -C - -o dumps/wikidata-all.json.bz2 \
  https://dumps.wikimedia.org/wikidatawiki/entities/latest-all.json.bz2
python run_pipeline.py prepare --work work \
  --wikipedia dumps/enwiki-pages-articles.xml.bz2 --wikidata dumps/wikidata-all.json.bz2
```

For reproducible runs, select dated snapshots and retain their release identifiers and checksums. The full dumps and derived indexes need substantial disk space. Preparation streams compressed XML and newline-delimited Wikidata entities. It writes article revisions, QIDs, types, directed text links and in-degrees to `work/pages.sqlite`, caption records to `work/image_records.jsonl`, and indexed visual evidence to `work/image_graph/image_graph.sqlite`. Inspect input names and counts in `work/preparation.json`. [English Wikipedia dumps](https://dumps.wikimedia.org/enwiki/) · [Wikidata dumps](https://dumps.wikimedia.org/wikidatawiki/entities/)

A visual edge connects the source article to an entity linked **inside an explicit file caption**. It proposes an association for the model to check against the image and competing images. The extractor skips redirects and namespace-prefixed link targets, and omits template expansion, infobox image fields and gallery markup. For the rendered-page input used in the paper, see the import instructions below. The text extractor keeps explicit article links and reads passages from the stored revision. Wikimedia image bytes are fetched on demand and cached in `work/image_cache/`. Image licenses vary by file.

### Import rendered-page associations

If you already have normalized rendered-page records, pass the corresponding shards during preparation. Each supplied stream replaces the matching wikitext-derived edges. Use dumps from the same snapshot for article evidence, QIDs and seed identities. This route preserves supplied caption associations, including associations recovered from rendered markup.

```sh
python run_pipeline.py prepare --work work-rendered \
  --wikipedia dumps/enwiki-pages-articles.xml.bz2 --wikidata dumps/wikidata-all.json.bz2 \
  --text-records rendered/text-*.jsonl --image-records rendered/image-*.jsonl
```

Each text record has a `url_unified` article ID and a `subchains` array of objects with target `url_unified` IDs (e.g. `/Birch`). Each image record has the source article's `url`, `title`, `id`, `wikidata_id`, and `images`. Each image has `caption`, a `urls` list of public Wikimedia image URLs and `links` containing objects with target Wikipedia article URLs under `url`. Supply one image record per source article. The manifest identifies both edge sources.

## Serve and generate

Start the read-only graph service in one terminal and leave it running.

```sh
python run_pipeline.py serve --work work
```

In a second terminal, activate the same environment and configure an OpenAI-compatible chat-completions endpoint. The writer extracts text relations and composes questions. The validator processes images, checks wording and semantics, and performs tool-free answering and grading in separate conversations. One vision-capable model can serve both roles.

```sh
. .venv/bin/activate
export OPENAI_BASE_URL='https://your-provider.example/v1'
export OPENAI_API_KEY='your-api-key'
export MMSA_TEACHER_MODEL='your-writer-model'
export MMSA_VALIDATION_MODEL='your-vision-model'
python run_pipeline.py linear --work work --output linear_output --target 10 --patterns VVV TVV VTV
python run_pipeline.py branch --work work --output branch_output --target 10
```

Omitting `MMSA_VALIDATION_MODEL` selects the writer for both roles. To host the validator separately, set `MMSA_VALIDATION_BASE_URL` and its own `MMSA_VALIDATION_API_KEY`. Both endpoints must return JSON when prompted; the validator must accept image data URLs.

Use a new output directory for each run. By default, `work/seeds.jsonl` supplies QID-backed articles grouped by their first instance type. To select a subset, pass `--seeds seeds.jsonl` with one record per line, e.g. `{"seed":"/Example_article","domain":"art"}`. Groups are shuffled reproducibly with `--shuffle-seed`. The per-seed path budget is `--attempts` (linear default 3 per pattern, branch default 6). The linear route finishes all requested patterns for the last seed and exports up to the target.

## Inspect results

- `questions.jsonl` contains accepted questions, answers, seed identities, patterns and evidence paths. `filtering.jsonl` records decisions, including rejections and errors.
- `cases/` holds the sampled paths, contact sheets, article evidence, model judgments and blind-check records. Linear candidates must pass visual-necessity and typed semantic checks. Branch candidates must have a unique grounded local intersection, with multiple alternatives when either condition is removed.
- `results/`, `manifest.json` and `summary.json` record outcomes, models, seed identity and progress. Exit status 0 means the export target was reached. Status 2 means the available seeds were exhausted.
- For passing linear questions, `terminal_filter_export.json` packages the terminal step for a downstream six-turn tool check. The export stores the solver input and reference answer separately.
