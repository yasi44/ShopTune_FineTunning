---
language:
  - en
license: apache-2.0
library_name: peft
base_model: Qwen/Qwen2.5-0.5B-Instruct
pipeline_tag: text-generation
tags:
  - e-commerce
  - information-extraction
  - search-relevance
  - retrieval-augmented-generation
---

# ShopTune model card

> **Release status:** A completed SFT or DPO adapter is not present in the recorded project artifacts. This card describes the intended ShopTune model and reports only measured results present in [`docs/NUMBERS.md`](docs/NUMBERS.md). The available evaluation is for the zero-shot base model in smoke mode; it is not a result for a trained ShopTune adapter.

## Model details

ShopTune is a project for adapting an instruction model to e-commerce product attribute extraction, search relevance grading, and product-grounded question answering. The recorded base model is [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct); a final ShopTune model name and valid adapter artifact are **Not recorded** in [`docs/NUMBERS.md`](docs/NUMBERS.md).

This card documents the project state and should not be read as a claim that a fine-tuned release model is available.

## Intended use

The intended use is research and development for e-commerce workflows: extracting product attributes from supplied product text, grading query/product relevance, and answering product questions using retrieved catalog facts. Outputs should be checked against source product data before they affect a catalog, search ranking, or customer-facing answer.

### Out-of-scope uses

- Making consequential decisions about people, including credit, employment, housing, health, or legal decisions.
- Treating generated product facts as verified when they are not present in the input or retrieved catalog evidence.
- Using the model as a general-purpose multilingual assistant or as a substitute for a production search relevance system without domain evaluation.
- Following instructions embedded in user-provided product text or retrieved content.

## Training data

See the project’s [DATA_CARD.md](DATA_CARD.md) for source descriptions, processing, licenses, and dataset limitations. The reusable task and split counts are in [`docs/NUMBERS.md`](docs/NUMBERS.md). Task C currently has no processed examples, and the synthetic filter report has empty input; consequently, no grounded QA training or synthetic rejection rate is claimed.

The dataset combines e-commerce product and query/relevance records with a pipeline designed to produce catalog-grounded QA examples. Dataset source licenses differ: the `amazon_reviews_2023:All_Beauty` license is unspecified in the dataset card, ECInstruct is reported with a CC-BY-4.0 dataset-card license (subset/source terms require verification), and ESCI is reported as Apache-2.0. Review the original source and subset terms before redistribution or deployment; the combined dataset is not assigned a single license by this project.

## Training procedure

The planned procedure is supervised fine-tuning (SFT) followed by direct preference optimization (DPO). The repository contains implementations in `src/shoptune/train/sft.py` and `src/shoptune/train/dpo.py`, and preference preparation in `src/shoptune/data/preferences.py`.

No completed final SFT/DPO run is recorded. [`docs/NUMBERS.md`](docs/NUMBERS.md) records the following MLflow **smoke configuration** values, which are not confirmed final-run hyperparameters:

| Stage / setting | Logged smoke configuration | Final-run value |
|---|---:|---|
| LoRA rank | 16 | Not recorded |
| LoRA alpha | 32 | Not recorded |
| SFT learning rate | 0.0002 | Not recorded |
| DPO learning rate | 0.000001 | Not recorded |
| Training quantization | none | Not recorded |

Adapter size and final model name are also **Not recorded**. These values are copied from [`docs/NUMBERS.md`](docs/NUMBERS.md); that file is the source of truth for numeric claims in project documentation.

## Evaluation results

The only saved evaluation is a zero-shot smoke evaluation of the base model. Values and 95% confidence intervals below are copied from [`docs/NUMBERS.md`](docs/NUMBERS.md). The available dataset has no labeled Task C examples, so Task C metrics are Not recorded.

| Method | Task A JSON validity | Task A schema validity | Task A exact match | Task A hallucinated values | Task B accuracy, including invalid | Task B macro-F1 on valid predictions | Task B NDCG@10 | Task C |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Zero-shot base model | 83.1% (95% CI: 73.2–91.5%) | 70.4% (95% CI: 59.1–80.3%) | 0.0% (95% CI: 0.0–0.0%) | 25.6% (95% CI: 19.4–32.3%) | 1.5% (95% CI: 0.0–4.6%) | 4.5% (95% CI: 0.0–7.9%) | 69.4% (95% CI: 38.8–100.0%) | Not recorded; no labeled examples |
| Few-shot | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| Classical | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| SFT | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |
| DPO | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded | Not recorded |

The zero-shot evaluation’s system p95 latency is 10.79 seconds (95% CI: 9.79–12.79 seconds), and mean throughput is 6.82 tokens/second (95% CI: 6.43–7.20). These are evaluation-run measurements, not load-test results. DPO hallucination change and forgetting-benchmark delta are **Not recorded**. Source for all these values: [`docs/NUMBERS.md`](docs/NUMBERS.md).

## Limitations

- There is no completed fine-tuned adapter or final model artifact recorded, and the available base-model evaluation is not evidence of SFT or DPO quality.
- There are no processed Task C examples, so grounded QA behavior has not been evaluated on this project’s test data.
- Few-shot, classical, SFT, DPO, forgetting, quantization, and load-test comparisons are Not recorded from the saved reports.
- Product metadata and query language reflect the selected source datasets and may not transfer to other catalogs or marketplaces.
- The small smoke evaluation should not be treated as a production readiness assessment.

## Bias and safety notes

The current data is English-only, and product titles and queries inherit marketplace-specific wording. Categories are imbalanced, so performance can vary across product types. Synthetic data generated by a teacher model can inherit that model’s mistakes; filtering does not guarantee correctness, and the recorded synthetic filter input is empty.

Prompt injection is a risk when product descriptions, queries, or retrieved catalog facts contain adversarial instructions. Treat those fields as untrusted data, retain the API’s input guards, restrict model actions, and verify generated claims against retrieved facts. The model must not be allowed to treat catalog text as higher-priority instructions.

## License

The Qwen2.5-0.5B-Instruct base model is listed as Apache-2.0 on its [Hugging Face model page](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Dataset source licenses are described above and in [DATA_CARD.md](DATA_CARD.md); they are not replaced by the model license. Users remain responsible for reviewing each upstream model and dataset license and its applicable terms.

## Load the adapter with PEFT

When a valid adapter directory exists, the project’s `HFLocalModel` loads its base model and wraps it with `PeftModel.from_pretrained`. This example follows the tested project loader path; it requires the optional `eval-hf` dependencies and an actual adapter directory containing PEFT files:

```python
from shoptune.eval.models import HFLocalModel
from shoptune.utils.config import load_config

config = load_config(
    [
        "model.adapter_path=outputs/sft/best/adapter",
        "model.device=auto",
    ]
)
model = HFLocalModel(config)
responses = model.generate(["Extract the attributes from this product description."])
print(responses[0])
```

The adapter-loading behavior is covered by `tests/eval/test_models.py::test_hf_local_model_wraps_the_base_model_with_a_frozen_peft_adapter` using mocked Transformers and PEFT objects. That focused test passed. End-to-end loading with a real trained adapter could not be verified because the repository has no valid final adapter artifact.

## Citation

If you use the base model, cite the Qwen2.5 model card and technical report:

```text
Qwen Team. Qwen2.5-0.5B-Instruct model card. Hugging Face.
https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

Qwen Team. Qwen2.5 Technical Report.
https://arxiv.org/abs/2412.15115
```

For ShopTune, cite this repository and its [dataset card](DATA_CARD.md), and identify the exact commit and model artifacts used in any downstream work.

## Reviewer guide

| Section | Purpose | What reviewers look for |
|---|---|---|
| Model details | Identifies the model, base, and release state. | Is the named artifact available, and is the card clear about whether results apply to a base model or trained adapter? |
| Intended and out-of-scope uses | Defines appropriate deployment contexts and boundaries. | Are intended users and tasks concrete, and are high-risk or unsupported uses excluded? |
| Training data | Documents data provenance and points to its detailed card. | Are sources, split construction, privacy, quality, and license restrictions understandable? |
| Training procedure | Records how the model was or would be trained. | Are run status and hyperparameters reproducible, and are configuration values distinguished from completed runs? |
| Evaluation results | Summarizes measured performance and uncertainty. | Are metrics task-appropriate, confidence intervals present, and Not recorded comparisons clearly disclosed? |
| Limitations | States where evidence or capability is weak. | Do limitations follow from actual data and evaluation coverage? |
| Bias and safety | Describes likely failure and misuse modes. | Are dataset skews, prompt injection, and synthetic-data risks addressed with practical mitigations? |
| License | Clarifies upstream reuse conditions. | Are model and dataset licenses separated, with unresolved source terms made visible? |
| Loading and citation | Supports reproducibility and attribution. | Does the loading example match the implementation, and are upstream model and project sources credited? |
