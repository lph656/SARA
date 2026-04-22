CUDA_VISIBLE_DEVICES=0 python run_wise_editing.py \
  --editing_method=WISE \
  --hparams_dir=../hparams/WISE/meditron-7b-1.yaml \
  --data_dir=../data/wise \
  --ds_size=1 \
  --data_type=medcf++_500set \
  --sequential_edit