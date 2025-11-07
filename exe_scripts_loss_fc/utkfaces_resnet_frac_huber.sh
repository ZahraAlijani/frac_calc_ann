archs=( resnet18 resnet34)
for arch in "${archs[@]}"
do
    # best params found with ab study
    a=( 0.3 0.5 0.7 0.9 1.1 1.3 1.5 1.7 )
    for (( i=0; i<${#a[@]}; i++ ));
    do
        # dont forget to change cuda device
        CUDA_VISIBLE_DEVICES=0, CUBLAS_WORKSPACE_CONFIG=:4096:8 python train_faces.py --model=$arch --activation_fc=relu --loss_fc=frac_huber --frac_order=${a[$i]} --deterministic --wandb=online --lr=0.1 --fp16 --grad_clip
    done
    CUDA_VISIBLE_DEVICES=0, CUBLAS_WORKSPACE_CONFIG=:4096:8 python train_faces.py --model=$arch --activation_fc=relu --loss_fc=huber --deterministic --wandb=online --lr=0.1 --fp16 --grad_clip
done
