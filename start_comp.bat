set CUDA_VISIBLE_DEVICES=0
python -m venv venv
call venv\Scripts\activate
python nitpick-chan.py %1 --output %~n1_comp2_scored --tier 10 --batch-size 32 --preset comprehensive
rem --models pickscore
rem --preset comprehensive