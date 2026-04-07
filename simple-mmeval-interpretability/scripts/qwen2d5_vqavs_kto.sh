export PYTHONPATH=./:$PYTHONPATH

BASE_MODEL="Qwen/Qwen2.5-VL-7B-Instruct"
ADAPTER_PATH="/raid/ztw/data/VQA-VS/saves/qwen2_5vl_7b/lora/kto"
# Use 7 GPUs and exclude GPU 0 by default.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,3,4,5,6,7}"
GPU_PER_PARALLEL="${GPU_PER_PARALLEL:-1}"
PARALLEL_PER_TASK="${PARALLEL_PER_TASK:-7}"

# 1) OOD real-image attention run
python mmeval/run.py \
 --model_name_or_path "$BASE_MODEL" \
 --adapter_path "$ADAPTER_PATH" \
 --dataset local@json \
 --infile "/raid/ztw/data/VQA-VS/vqa_vs_ood_sampled_9000.json" \
 --img_dir "/raid/ztw/data/VQA-VS" \
 --out_dir "/raid/ztw/simple-mmeval-interpretability/results/qwen2_5_vl_7b_kto_vqavs_ood_attn" \
 --attn_analysis \
 --expected_frames 0 \
 --gpu_per_parallel "$GPU_PER_PARALLEL" \
 --parallel_per_task "$PARALLEL_PER_TASK"

# 2) OOD no-image run (question-only, no attention)
python mmeval/run.py \
 --model_name_or_path "$BASE_MODEL" \
 --adapter_path "$ADAPTER_PATH" \
 --dataset local@json \
 --infile "/raid/ztw/data/VQA-VS/vqa_vs_ood_sampled_9000_question_only.json" \
 --img_dir "/raid/ztw/data/VQA-VS" \
 --out_dir "/raid/ztw/simple-mmeval-interpretability/results/qwen2_5_vl_7b_kto_vqavs_ood_no_image" \
 --gpu_per_parallel "$GPU_PER_PARALLEL" \
 --parallel_per_task "$PARALLEL_PER_TASK"

# 3) OOD empty-image attention run
python mmeval/run.py \
 --model_name_or_path "$BASE_MODEL" \
 --adapter_path "$ADAPTER_PATH" \
 --dataset local@json \
 --infile "/raid/ztw/data/VQA-VS/vqa_vs_ood_sampled_9000_empty_image.json" \
 --img_dir "/raid/ztw/data/VQA-VS" \
 --out_dir "/raid/ztw/simple-mmeval-interpretability/results/qwen2_5_vl_7b_kto_vqavs_ood_attn_empty" \
 --attn_analysis \
 --expected_frames 0 \
 --gpu_per_parallel "$GPU_PER_PARALLEL" \
 --parallel_per_task "$PARALLEL_PER_TASK"

# 4) IID real-image attention run
python mmeval/run.py \
 --model_name_or_path "$BASE_MODEL" \
 --adapter_path "$ADAPTER_PATH" \
 --dataset local@json \
 --infile "/raid/ztw/data/VQA-VS/vqa_vs_iid_test_sampled_1000.json" \
 --img_dir "/raid/ztw/data/VQA-VS" \
 --out_dir "/raid/ztw/simple-mmeval-interpretability/results/qwen2_5_vl_7b_kto_vqavs_iid_attn" \
 --attn_analysis \
 --expected_frames 0 \
 --gpu_per_parallel "$GPU_PER_PARALLEL" \
 --parallel_per_task "$PARALLEL_PER_TASK"

# 5) IID no-image run (question-only, no attention)
python mmeval/run.py \
 --model_name_or_path "$BASE_MODEL" \
 --adapter_path "$ADAPTER_PATH" \
 --dataset local@json \
 --infile "/raid/ztw/data/VQA-VS/vqa_vs_iid_test_sampled_1000_question_only.json" \
 --img_dir "/raid/ztw/data/VQA-VS" \
 --out_dir "/raid/ztw/simple-mmeval-interpretability/results/qwen2_5_vl_7b_kto_vqavs_iid_no_image" \
 --gpu_per_parallel "$GPU_PER_PARALLEL" \
 --parallel_per_task "$PARALLEL_PER_TASK"

# 6) IID empty-image attention run
python mmeval/run.py \
 --model_name_or_path "$BASE_MODEL" \
 --adapter_path "$ADAPTER_PATH" \
 --dataset local@json \
 --infile "/raid/ztw/data/VQA-VS/vqa_vs_iid_test_sampled_1000_empty_image.json" \
 --img_dir "/raid/ztw/data/VQA-VS" \
 --out_dir "/raid/ztw/simple-mmeval-interpretability/results/qwen2_5_vl_7b_kto_vqavs_iid_attn_empty" \
 --attn_analysis \
 --expected_frames 0 \
 --gpu_per_parallel "$GPU_PER_PARALLEL" \
 --parallel_per_task "$PARALLEL_PER_TASK"
