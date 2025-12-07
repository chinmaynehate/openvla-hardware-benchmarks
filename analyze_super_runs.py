python analyze_super_runs.py \
  --logs_root ./experiments/logs \
  --out ./plots \
  --run "BF16 + FA2::a100_spatial_tier1_bf16_fa2_final" \
  --run "FP16 + FA2::a100_spatial_tier1_fp16_fa2_final" \
  --run "INT8 (bf16 compute) + FA2::a100_spatial_tier2_int8_bf16compute_fa2_final" \
  --run "NF4 (bf16 compute) + FA2::a100_spatial_tier2_nf4_bf16compute_fa2_final" \
  --run "BF16 + SDPA::a100_spatial_tier3_bf16_sdpa_final"





python analyze_super_runs.py \
  --logs_root ./experiments/logs \
  --out ./plots_h200 \
  --run "BF16 + FA2::h200_spatial_tier1_bf16_fa2_final" \
  --run "FP16 + FA2::h200_spatial_tier1_fp16_fa2_final" \
  --run "INT8 (bf16 compute) + FA2::h200_spatial_tier2_int8_bf16compute_fa2_final" \
  --run "NF4 (bf16 compute) + FA2::h200_spatial_tier2_nf4_bf16compute_fa2_final" \
  --run "BF16 + SDPA::h200_spatial_tier3_bf16_sdpa_final"


  srun --account=bfgy-delta-gpu \
     --partition=gpuH200x8-interactive \
     --nodes=1 \
     --ntasks=1 \
     --gpus-per-node=1 \
     --cpus-per-task=4 \
     --mem=48g \
     --time=01:00:00 \
     --pty bash



python analyze_super_runs.py \
  --logs_root ./experiments/logs \
  --out ./plots_a100_test_rhel9 \
  --run "BF16 + FA2::a100_spatial_tier1_bf16_fa2_final_dec5" 
