@echo off
cd /d "D:\1001TS-Stationary\cemre\betise"
echo Training started at %date% %time% >> "D:\1001TS-Stationary\cemre\betise\model\multi_task_model\regime_pointwise_training.log"
"C:\Users\project1\.conda\envs\ts-cemre\python.exe" -u -m model.multi_task_model.train_hybrid --train-root "D:\1001TS-Stationary\cemre\betise\model\multi_task_model\datasets\train" --val-root "D:\1001TS-Stationary\cemre\betise\model\multi_task_model\datasets\validation" --epochs 30 --lr 0.0001 --name regime-pointwise-fullseries --wandb >> "D:\1001TS-Stationary\cemre\betise\model\multi_task_model\regime_pointwise_training.log" 2>&1
