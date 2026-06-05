python -m venv venv
call venv\Scripts\activate
python.exe -m pip install --upgrade pip
pip install torch==2.11.0 torchvision torchaudio xformers --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
