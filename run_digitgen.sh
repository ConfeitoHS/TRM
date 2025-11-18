run_name="pretrain_att_arith_digitgen_32_5to100"
torchrun --nproc-per-node=8 --master_port=29501 pretrain.py \
arch=trm \
data_paths="[data/arith-digitgen-5to100]" \
evaluators="[]" \
epochs=50 eval_interval=5 \
lr=1e-4 puzzle_emb_lr=1e-4 weight_decay=1.0 puzzle_emb_weight_decay=1.0 \
arch.L_layers=2 \
arch.H_cycles=3 arch.L_cycles=6 \
arch.halt_max_steps=32 \
+arch.halt_max_steps_eval=128 \
+run_name=${run_name} ema=True \
+project_name="Arith-Lengen"