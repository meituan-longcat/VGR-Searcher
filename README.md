# VGR-Searcher: Enhancing Visually Grounded Reasoning for Multimodal Search Agents

[![arXiv](https://img.shields.io/badge/arXiv-2611.35691-b31b1b)](https://arxiv.org/abs/2611.35691)
[![RL checkpoint](https://img.shields.io/badge/Hugging_Face-VGR--Searcher--9B-ffd21e)](https://huggingface.co/meituan-longcat/VGR-Searcher-9B)
[![SFT checkpoint](https://img.shields.io/badge/Hugging_Face-VGR--Searcher--9B--SFT-ffd21e)](https://huggingface.co/meituan-longcat/VGR-Searcher-9B-SFT)
[![Dataset](https://img.shields.io/badge/Hugging_Face-VGR--Searcher--Data-ffd21e)](https://huggingface.co/datasets/meituan-longcat/VGR-Searcher-Data)

VGR-Searcher is a 9B multimodal agent that searches the web, inspects images, and follows visual clues across multiple searches. We construct questions from Wikipedia by comparing semantically related images and by combining reasoning branches that identify a unique answer together. We train the agent on expert demonstrations and then apply reinforcement learning.

![Figure 1. From Wikipedia graphs to verified questions, expert trajectories and agent training.](assets/figure-1.png)

## Run the code

- **[Evaluate a checkpoint](evaluation/README.md)** — Deploy VGR-Searcher and a shared evidence-extraction and judging model, Qwen3.6-35B-A3B. Configure SerpApi and OSS, then generate and grade trajectories with the seven-tool harness.
- **[Construct questions](construct_MMSAQA/README.md)** — Build text and image graphs from public dumps, start the graph service, and generate sequential or branch-intersection questions.
- **[Inspect an example](examples/question.jsonl)** — A branch-intersection question with its reference answer, ready for the evaluation CLI.

## Benchmark results

VGR-Searcher-9B achieves **68.9%** mean accuracy across ten multimodal search benchmarks, including **48.2%** on MM-BrowseComp and **52.0%** on BrowseComp-V³. The SFT and RL scores are means over three independent runs.

![Table 2. Multimodal search accuracy across ten benchmarks.](assets/main-results.png)

## License

The code is licensed under [Apache-2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and terms applicable to reused components.
