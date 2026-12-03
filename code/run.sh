python3 -m torch.distributed.launch \
    --nproc_per_node=8 \
    main_ema.py \
    --cfg xxx \
    --data-path xxx \
    --output xxx \
    --model-ema \
    --model-ema-decay 0.99982