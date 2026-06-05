set CUDA_VISIBLE_DEVICES=0
python -m venv venv
call venv\Scripts\activate

python train_pickscore.py ^
--train-csv "preference_pairs_train.csv" ^
--val-csv "preference_pairs_val.csv" ^
--output-dir ./models/pickscore_custom ^
--batch-size 64 ^
--grad-accum 1 ^
--epochs 3 ^
--lr 1e-5