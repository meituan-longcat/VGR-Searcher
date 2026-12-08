# Evaluate VGR-Searcher

Run these commands from `evaluation/` on Linux or macOS using Python 3.10+. The agent and auxiliary model each need an OpenAI-compatible inference endpoint.

## Deploy the models

Start the two services on separate GPU allocations using a vLLM installation that supports both checkpoints. Set tensor parallelism to suit each allocation. The first service runs the search agent. The second runs Qwen3.6-35B-A3B for both webpage evidence extraction and VDR judging.

```sh
vllm serve meituan-longcat/VGR-Searcher-9B --served-model-name VGR-Searcher-9B \
  --port 8000 --max-model-len 262144 --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --limit-mm-per-prompt '{"image":512,"video":4}'
```

```sh
vllm serve Qwen/Qwen3.6-35B-A3B --port 8001 \
  --max-model-len 262144 --reasoning-parser qwen3
```

For the SFT checkpoint, use `meituan-longcat/VGR-Searcher-9B-SFT` and set both the served name and `EVAL_MODEL_NAME` to `VGR-Searcher-9B-SFT`.

## Configure the tools

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit the model endpoints and credentials in `.env`. Set `SERPAPI_API_KEY` for Google Search, Scholar, Images and Lens. Set `OSS_ENDPOINT`, `OSS_REGION`, `OSS_BUCKET`, `OSS_ACCESS_KEY_ID` and `OSS_ACCESS_KEY_SECRET` for a bucket you control. Use the region ID and its public HTTPS endpoint. VisualSearch uploads query images under `images/` and gives Lens a one-hour signed URL. Configure a lifecycle rule to expire these temporary objects. The evaluation host needs outbound access to search results, images, and pages. [SerpApi](https://serpapi.com/) · [OSS](https://www.alibabacloud.com/help/en/oss/) · [Vision-DeepResearch](https://github.com/Osilly/Vision-DeepResearch)

## Generate and grade

```sh
set -a
. ./.env
set +a
python run_eval.py ../examples/question.jsonl example --jobs 1 --log-dir runs/example
```

Each JSONL row needs a `question` and a reference `answer` for grading. Optional fields include `id`, `images` (a list of local paths or public URLs), and `answer_aliases`. Resolve relative image paths from the working directory. The runner also accepts JSON arrays and CSV. Use `--generate-only` to save trajectories first, then `--score-only` with the same input, key, and directory to grade them. Repeating a command resumes the same run.

The default profile enables thinking and exposes Search, ScholarSearch, ImageSearch, VisualSearch, ImageRead, ImageZoomIn and LinkReader in that order. VisualSearch fuses five Lens result lists. The main model has a 262,144-token context and uses assistant prefill for the final answer at the context boundary. Generation allows up to 200 assistant turns. Set `CONTEXT_TOKENIZER_PATH` to the local checkpoint tokenizer for tokenizer-based text budgeting.

The VDR judge gives one yes/no decision per completed answer. Per-question decisions are written to `grades/` and aggregate metrics to `scores/<key>.json`. The score file includes accuracy, coverage, and separate counts for incomplete generations and grading failures.

## Paper benchmarks

Use the official splits and preserve original question identities and reference aliases. Use the following counts to check coverage for each independent pass.

| Benchmark | Scored questions | Benchmark | Scored questions |
| --- | ---: | --- | ---: |
| MMSearch | 300 | VDR-Bench (mini) | 500 |
| BrowseComp-VL | 399 (199 L1 + 200 L2) | MMSearch-Plus | 310 |
| SimpleVQA | 300 | MM-BrowseComp | 224 |
| LiveVQA | 300 | VisBrowse-Bench | 169 |
| FVQA | 300 | BrowseComp-V³ | 300 |

Two converters are provided for encrypted distributions.

```sh
python -m pip install pyarrow huggingface_hub cryptography
hf download Cie1/MMSearch-Plus --repo-type dataset \
  --revision 161a60d469b67cd14a0621ae2ab66d902df02df9 \
  --include '*.arrow' --local-dir data/mmsearch-raw
python benchmarks/mmsearch_plus.py --raw-dir data/mmsearch-raw \
  --out data/mmsearch_plus.jsonl --images-dir data/mmsearch-images
hf download Halcyon-Zhang/BrowseComp-V3 --repo-type dataset --local-dir data/BrowseComp-V3
python benchmarks/browsecomp_v3.py --src data/BrowseComp-V3 --out data/browsecomp_v3.jsonl
```

For MMSearch-Plus, point `--raw-dir` to the snapshot containing `data-*.arrow`. The scored split contains 310 questions with reference answers. For BrowseComp-V³, download the official release with its scripts, encrypted records and images. [MMSearch-Plus](https://huggingface.co/datasets/Cie1/MMSearch-Plus) · [BrowseComp-V³](https://huggingface.co/datasets/Halcyon-Zhang/BrowseComp-V3)

Run each benchmark three times in independent directories. For example:

```sh
for run in 1 2 3; do
  python run_eval.py data/mmsearch_plus.jsonl mmsearch_plus --log-dir "runs/pass-$run"
done
```

For each benchmark, report mean accuracy and sample standard deviation over the three passes. Pool BrowseComp-VL L1 and L2 by question for its main-table score. Compute the ten-benchmark average within each pass before summarizing across passes.
