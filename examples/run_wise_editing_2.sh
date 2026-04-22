CUDA_VISIBLE_DEVICES=1 python run_wise_editing.py \
  --editing_method=WISE \
  --hparams_dir=../hparams/WISE/meditron-7b-2.yaml \
  --data_dir=../data/wise \
  --ds_size=10 \
  --data_type=medcf++_500set \
  --sequential_edit