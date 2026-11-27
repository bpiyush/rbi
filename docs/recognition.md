# Recognition and evaluation data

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
