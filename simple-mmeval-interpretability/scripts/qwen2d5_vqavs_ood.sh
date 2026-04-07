export PYTHONPATH=./:$PYTHONPATH

# 1) Real-image attention run
python mmeval/run.py \
 --model_name_or_path "Qwen/Qwen2.5-VL-7B-Instruct" \
 --dataset local@json \
 --infile "/raid/ztw/data/VQA-VS/vqa_vs_ood_sampled_9000.json" \
 --img_dir "/raid/ztw/data/VQA-VS" \
 --out_dir "/raid/ztw/simple-mmeval-interpretability/results/qwen2_5_vl_7b_vqavs_ood_attn" \
 --attn_analysis \
 --expected_frames 0 \
 --gpu_per_parallel 1 \
 --parallel_per_task 8

# 2) No-image run (question-only, no attention analysis)
python mmeval/run.py \
 --model_name_or_path "Qwen/Qwen2.5-VL-7B-Instruct" \
 --dataset local@json \
 --infile "/raid/ztw/data/VQA-VS/vqa_vs_ood_sampled_9000_question_only.json" \
 --img_dir "/raid/ztw/data/VQA-VS" \
 --out_dir "/raid/ztw/simple-mmeval-interpretability/results/qwen2_5_vl_7b_vqavs_ood_no_image" \
 --gpu_per_parallel 1 \
 --parallel_per_task 8

# 3) Empty-image attention run (same questions/prompts, media replaced by one empty image)
python mmeval/run.py \
 --model_name_or_path "Qwen/Qwen2.5-VL-7B-Instruct" \
 --dataset local@json \
 --infile "/raid/ztw/data/VQA-VS/vqa_vs_ood_sampled_9000_empty_image.json" \
 --img_dir "/raid/ztw/data/VQA-VS" \
 --out_dir "/raid/ztw/simple-mmeval-interpretability/results/qwen2_5_vl_7b_vqavs_attn_empty" \
 --attn_analysis \
 --expected_frames 0 \
 --gpu_per_parallel 1 \
 --parallel_per_task 8