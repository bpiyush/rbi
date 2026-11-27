# Recognition and MLLM fine-tuning data

The primary release path is JKP → RGB generation and its training pipeline. A small recognition interface is included so the generated video can be classified without importing the original research repository.

## Prepare video JSONL

The exporter accepts the included NTU training CSV schema (`video_id`, `class_id`, `class_name`) and benchmark schema (`id`, `action_id`, `action`). It checks that every requested video exists. For benchmark IDs it appends `_rgb` by default; use `--suffix ''` for generated files named with the bare benchmark ID.

```bash
python -m rbi.mllm_data \
  --split configs/splits/ntu-johansson-test-525.csv \
  --video-dir /path/to/jkp_cropped_832x480 --output outputs/ntu525-jkp.jsonl

python -m rbi.mllm_data \
  --split configs/splits/ntu-johansson-test-525.csv \
  --video-dir /path/to/generated --suffix '' --output outputs/ntu525-generated.jsonl
```

The JSONL contains `id`, `messages` (system, user prompt, target label), and `videos` (one absolute path). The target assistant response is removed before recognition inference. Choice labels come from the full selected split before applying `--limit`.

## Minimal Qwen3-VL evaluation

The main GPU environment already includes the required Transformers implementation:

```bash
python -m rbi.recognize outputs/ntu525-generated.jsonl \
  --model Qwen/Qwen3-VL-2B-Instruct --frames 16 \
  --output outputs/ntu525-generated-predictions.jsonl
```

This reads uniformly sampled video frames with their timestamps, uses greedy decoding, and scores exact label matches after case/whitespace normalization. Empty and malformed answers remain in the denominator as incorrect. It writes each raw prediction and a summary metrics JSON. Model downloads are separate from the LTX adapter download.

This intentionally small interface uses Transformers, SDPA, fixed choice order, and a direct label instruction. **It is not a reproduction of the paper's complete MLLM sweep**, which includes other models, model-specific frame/token budgets, shuffled choices, closed providers, and additional protocols. Those experiment launchers and external API integrations are not copied into the minimal release. No closed-provider requests are made by this code.

## Original Qwen3-VL SFT recipe

`scripts/train_mllm.sh` is a portable extraction of the original Qwen3-VL ms-swift recipe: three epochs, rank 8 / alpha 32, learning rate 1e-4, frozen vision tower and aligner, 16-frame cap, and DeepSpeed ZeRO-2. It accepts paths instead of cluster-specific defaults, disables WandB, and uses SDPA rather than requiring FlashAttention.

Use a **separate environment** with a compatible [ms-swift](https://github.com/modelscope/ms-swift) installation; it is not installed into the frozen LTX environment. Export training and an independent development split with `rbi.mllm_data`, then run:

```bash
NPROC_PER_NODE=4 bash scripts/train_mllm.sh \
  /path/to/Qwen3-VL-8B-Instruct \
  outputs/train.jsonl outputs/development.jsonl outputs/mllm-run
```

Do not tune on the benchmark test split. The SFT launcher is included as a source recipe and was syntax-checked; an MLLM fine-tuning run and a separate locked ms-swift environment were **not** validated in this release. The tested training path in the main README is LTX IC-LoRA training.
