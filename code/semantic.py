import hashlib,json,sys
from pathlib import Path
from bert_score import score
from bert_score.utils import model2layers

name='microsoft/deberta-large-mnli'
local=Path('backbone/pytorch_model.bin')
kwargs=dict(model_type=name)
if local.exists():
    with local.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='3abd875c9e6dd137a689a1fa1a433f0c2d6bc7462afc42a0095878f88f23be87'
    kwargs=dict(model_type='backbone',num_layers=model2layers[name])

files=sorted(Path('results').glob('test_*.json'))
rows=[r for file in files for r in json.loads(file.read_text('utf8'))['rows']]
assert files and len(rows)==1000*len(files)
_,_,f1=score([r['hyp'] for r in rows],[r['en'] for r in rows],lang='en',verbose=True,**kwargs)
out={}
for file,scores in zip(files,f1.split(1000)):
    out[file.stem]=dict(mean=scores.mean().item(),scores=scores.tolist())
    print(file.stem,out[file.stem]['mean'])
Path('results/bert.json').write_text(json.dumps(out))
