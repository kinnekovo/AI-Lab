from evaluate import load,metrics,read,tokenizer,dev,BLEU
from pathlib import Path
import numpy as np
import torch,json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

root=Path('results')
def get(path):
    return json.loads(path.read_text('utf8'))

def table(name,rows):
    with (root/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

names={'gru':'GRU','att':'GRU + attention','tf4':'Transformer 4+4','tf':'Transformer 3+3','tf2':'Transformer 3+3 tuned','att2':'GRU + attention tuned'}
colors=['#a04d26','#008373','#374ca1','#9775bd','#605447','#3a839f']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'axes.titleweight':'bold'})
fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
stats=[]
for i,(tag,name) in enumerate(names.items()):
    run=get(root/f'{tag}.json')
    h=run.pop('history')
    best=min(h,key=lambda r:r['val'])
    stats.append(dict(**run,best_epoch=best['epoch'],nll=best['val'],seconds=sum(r['seconds'] for r in h)))
    if i>3: continue
    for ax,key,title in zip(axes.flat,['train','val','grad','seconds'],['Training loss (smoothed)','Validation NLL','Gradient norm before clipping','Cumulative training time (s)']):
        y=[r[key] for r in h]
        ax.plot(range(1,len(y)+1),np.cumsum(y) if key=='seconds' else y,color=colors[i],label=name,lw=2)
        ax.set(title=title,xlabel='Epoch')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis='y',alpha=.2)
axes[0,0].legend(frameon=False)
fig.savefig(root/'training.png',dpi=180)
table('training',stats)
bert=get(root/'bert.json') if (root/'bert.json').exists() else {}
summary=[]
groups=[]
samples=read('test')
bootstrap={}
rng=np.random.default_rng(42)
indices=rng.integers(0,1000,(2000,1000))
for split in ['val','test']:
    for file in sorted(root.glob(split+'_*.json')):
        obj=get(file)
        rows=obj['rows']
        tag=obj['tag']
        summary.append(dict(split=split,tag=tag,beam=obj['k'],alpha=obj['alpha'],**obj['score'],BERTScore=bert.get(file.stem,{}).get('mean','')))
        if split!='test': continue
        assert [(r['de'],r['en']) for r in rows]==[(r['de'],r['en']) for r in samples]
        for r,s in zip(rows,samples):
            s[tag]=r['hyp']
        for lo,hi in [(1,8),(9,13),(14,1000)]:
            part=[r for r in rows if lo<=len(r['de'].split())<=hi]
            groups.append(dict(tag=tag,minimum=lo,maximum=hi,count=len(part),**metrics([r['hyp'] for r in part],[r['en'] for r in part])))
        metric=BLEU()
        # Resample the same sentence indices across systems and recompute corpus BLEU.
        st=np.array(metric._extract_corpus_statistics([r['hyp'] for r in rows],[[r['en'] for r in rows]]))
        bootstrap[tag]=np.array([metric._compute_score_from_stats(st[ix].sum(0).tolist()).score for ix in indices])
table('metrics',summary)
table('by_length',groups)
table('translations',samples)
intervals=[]
for a,b in [('att','gru'),('tf4','gru'),('tf4','att'),('tf4','tf')]:
    lo,hi=np.percentile(bootstrap[a]-bootstrap[b],[2.5,97.5])
    intervals.append(dict(comparison=a+' minus '+b,lower=lo,upper=hi))
table('paired_bleu4',intervals)

# Replay the generated prefix to recover the alignment for each next subword.
tok=tokenizer()
row=samples[0]
src=[1]+tok.encode(row['de'])+[2]
target=[1]+tok.encode(row['att'])+[2]
model=load('att')
with torch.inference_mode():
    model(torch.tensor([src],device=dev),torch.tensor([target[:-1]],device=dev))
fig,ax=plt.subplots(figsize=(10,7),layout='constrained')
im=ax.imshow(model.weights[0].cpu().numpy(),cmap='viridis',aspect='auto',vmin=0,vmax=1)
ax.set_xticks(range(len(src)),tok.id_to_piece(src),rotation=55,ha='right')
ax.set_yticks(range(len(target)-1),tok.id_to_piece(target[1:]))
ax.set(title='GRU attention  /  test sentence 1',xlabel='German source',ylabel='Predicted English subword')
fig.colorbar(im,ax=ax,label='Attention weight')
fig.savefig(root/'attention.png',dpi=170)
