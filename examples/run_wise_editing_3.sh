CUDA_VISIBLE_DEVICES=2 python run_wise_editing.py \
  --editing_method=WISE \
  --hparams_dir=../hparams/WISE/meditron-7b-3.yaml \
  --data_dir=../data/wise \
  --ds_size=50 \
  --data_type=medcf++_500set \
  --sequential_edit