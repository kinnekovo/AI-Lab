"""Fetch the original Multi30k split files into data/."""
from pathlib import Path
import hashlib,os,urllib.request

base=os.getenv('HF_ENDPOINT','https://huggingface.co').rstrip('/')
Path('data').mkdir(exist_ok=True)
Path('results').mkdir(exist_ok=True)
Path('models').mkdir(exist_ok=True)
for split,sha in zip(('test','train','val'),(
    '0b997c04e05614fdca57c7997bb42822db69b4177d6dc96d80a5a6af8a758588',
    'de8a1bb324fcf14c44b17b2baee60304c9aba9e5f5889da8a955ffffebc71abb',
    'f23e04140ebb001299365cd1d041da54c6cdd970b6eba64b7124242580f05e52')):
    path=Path(f'data/{split}.jsonl')
    if not path.exists():
        urllib.request.urlretrieve(f'{base}/datasets/bentrevett/multi30k/resolve/main/{path.name}',path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha, path
    print(path,'OK')
