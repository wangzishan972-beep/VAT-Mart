#!/bin/bash
# 仅评估：加载 data/RL_PushDoor_1 的 TD3 权重，在验证集上跑一遍（不训练）
cd "$(dirname "$0")/.."
OUT_BASE="${OUT_BASE:-/home/wzs/项目/VAT-Mart/data}"
RL_CKPT_DIR="${RL_CKPT_DIR:-$OUT_BASE/RL_PushDoor_1}"
RL_EPOCH="${RL_LOAD_EPOCH:-1000}"
VAL_LIST="${VAL_LIST:-../stats/train_VAT_test_data_list.txt}"

"${PYTHON:-../.venv/bin/python}" RL_train_push_door_mp.py \
    --primact_type pushing \
    --action_type PushDoor \
    --out_dir "$OUT_BASE" \
    --trial_id 0 \
    --batch_size 512 \
    --replay_buffer_size 2048 \
    --pos_range 0.4 \
    --explore_noise_scale 0.0 \
    --eval_noise_scale 0.0 \
    --noise_decay 1.0 \
    --guidance_reward 300.0 \
    --success_reward 500 \
    --threshold 0.3 \
    --task_lower 10.0 \
    --task_upper 70.0 \
    --with_step 0 \
    --state_initial_position \
    --state_joint_origins \
    --state_initial_dir \
    --use_random_up \
    --up_norm_thresh -0.866 \
    --pred_world_xyz 0 \
    --pred_residual_world_xyz 1 \
    --pred_residual_root_qpos 0 \
    --early_stop \
    --state_axes_all \
    --wp_rot \
    --rot_degree 30.0 \
    --no_gui \
    --num_steps 4 \
    --task_succ_margin 0.10 \
    --num_processes 1 \
    --eval_only \
    --RL_ckpt_dir "$RL_CKPT_DIR" \
    --RL_load_epoch "$RL_EPOCH" \
    --val_list "$VAL_LIST"
