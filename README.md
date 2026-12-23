# ProcEvo: Self-Evolving Multi-Agent Orchestration via Process-Guided Attribution

**Accepted at ICLR 2027** · [Paper](https://arxiv.org/abs/2612.36225) · [Installation](#installation) · [Quick Start](#quick-start) · [Configuration](#configuration) · [Experiments](#experiments) · [Citation](#citation)

ProcEvo learns which agent to call next and when to stop. **Process Cards** record what each agent contributed. **Verified Progress Credit** uses a checklist to assess the evidence for each step. The orchestrator learns from both verified progress and final outcomes through PPO, with **quality-aware stopping** to limit premature answers.

![ProcEvo framework showing multi-agent execution, transition attribution and policy optimization](assets/procevo.png)

## Installation

Use Python 3.11. From the repository root:

```bash
cd ProcEvo
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Run the remaining commands from `ProcEvo/`.

## Quick Start

Check the configuration offline:

```bash
python quickstart.py --check-config
```

Run three synthetic tasks on CPU using your API key. API calls may incur charges.

```bash
export OPENAI_API_KEY="your-key"
python quickstart.py
```

The agent uses `gpt-4.1-mini`. The judge uses `deepseek-v3.2` with `gpt-4.1-mini` as fallback. Set `OPENAI_BASE_URL` for a compatible endpoint and `JUDGE_API_KEY` and `JUDGE_BASE_URL` for a separate judge provider.

Use `--tasks 1` for a single question or `--max-steps N` to limit steps. Results are saved in `results/quickstart/`.

## Configuration

| File | Purpose |
| --- | --- |
| [global.yaml](ProcEvo/config/global.yaml) | Model paths, Process Cards and graph limits |
| [policy.json](ProcEvo/config/policy.json) | Device, checkpoints, judge and PPO settings |
| [personas/](ProcEvo/personas/) | Agent roles for benchmarks and Quick Start |
| [prompts/](ProcEvo/prompts/) | Agent instructions, state construction and evidence checks |

## Experiments

- In `config/global.yaml`, set `model_weight_path` to local reward-model weights (recommended: `Skywork-Reward-V2-Qwen3-8B`). Use CUDA.
- In `config/policy.json`, set `paths.model_path` and enable `training.loading` to load a checkpoint.

### Dataset preparation

Place datasets under `ProcEvo/data/`.

```text
data/
├── MMLU-Pro/{validation,test}.parquet
├── GSM-Hard/{train,test}.parquet
├── HLE/{validation,test}.parquet
├── SRDD/SRDD.csv
└── CW/creative_writing.jsonl
```

HLE supports text multiple-choice items. HumanEval (`HE`) uses the standard data location of the `human-eval` package.

### Example runs

```bash
python main.py MMLU-Pro validation --data_limit 10
python main.py gsm-hard train --data_limit 10
python main.py gsm-hard test --data_limit 10
```

Results are saved in `results/`. Run external tools in an isolated environment.

## Tests

```bash
pytest -q
```

## Paper

[ProcEvo: Self-Evolving Multi-Agent Orchestration via Process-Guided Attribution](https://arxiv.org/abs/2612.36225)

## Citation

```bibtex
@misc{li2026procevoselfevolvingmultiagentorchestration,
  title={ProcEvo: Self-Evolving Multi-Agent Orchestration via Process-Guided Attribution},
  author={Mingyu Li and Zhi Zheng and Hongzuo Shi and Xiaoguang Wu and Hui Xiong},
  year={2026},
  eprint={2612.36225},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2612.36225},
}
```

Original ProcEvo code is licensed under the [Apache License 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md)
