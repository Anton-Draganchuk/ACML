python run.py \
    --model "${QWEN_MODEL:-qwen2.5-7b}" \
    --task crosswords \
    --task_start_index 0 \
    --task_end_index 20 \
    --naive_run \
    --prompt_sample standard \
    --n_generate_sample 10 
