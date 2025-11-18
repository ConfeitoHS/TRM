run_name="pretrain_mlp_t_sudoku_ctm_mem6_fix"
torchrun --nproc-per-node=8 --master_port=29501 pretrain.py \
arch=trm_ctm \
data_paths="[data/sudoku-extreme-1k-aug-1000]" \
evaluators="[]" \
epochs=50000 eval_interval=5000 \
lr=1e-4 puzzle_emb_lr=1e-4 weight_decay=1.0 puzzle_emb_weight_decay=1.0 \
arch.use_nlm=True \
arch.mlp_t=True arch.pos_encodings=none \
arch.L_layers=2 arch.H_layers=2 \
arch.H_cycles=3 arch.L_cycles=6 \
arch.memory_length=6 \
+run_name=${run_name} ema=True \
+project_name="Arith-Sudoku"