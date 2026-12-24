from train import Model,read,tokenizer,dev
import sys,json,time
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.nn import functional as F
from sacrebleu.metrics import BLEU
from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

def load(tag):
    config=json.loads(Path(f'results/{tag}.json').read_text())
    model=Model(config['kind'],config['p'])
    model.load_state_dict(torch.load(f'models/{tag}.pt',map_location='cpu',weights_only=True))
    return model.to(dev).eval()

@torch.inference_mode()
def generate(model,s,k,alpha,limit=52):
    b=len(s)
    state=tuple(x.repeat_interleave(k,0) for x in model.encode(s))
    seq=s.new_ones((b,k,1))
    score=torch.full((b,k),-torch.inf,device=dev)
    score[:,0]=0
    lengths=s.new_zeros(b,k)
    for i in range(limit):
        h=model.decode(seq.flatten(0,1),state)[:,-1]
        logp=F.linear(h,model.emb.weight).log_softmax(-1).view(b,k,-1)
        done=seq[:,:,-1].eq(2)
        logp[:,:,:2]=-torch.inf
        logp[:,:,3]=-torch.inf
        logp.masked_fill_(done[...,None],-torch.inf)
        logp[:,:,2].masked_fill_(done,0)
        raw=score[:,:,None]+logp
        lengths=lengths+(~done)
        ranks=raw/((5+lengths[:,:,None])/6)**alpha
        idx=ranks.flatten(1).topk(k).indices
        parent=idx//raw.size(-1)
        score=raw.flatten(1).gather(1,idx)
        lengths=lengths.gather(1,parent)
        seq=torch.cat((seq.gather(1,parent[...,None].expand(-1,-1,i+1)),(idx%raw.size(-1))[...,None]),-1)
        if i%4==3 and seq[:,:,-1].eq(2).all():
            break
    return [x[1:x.index(2)] if 2 in x else x[1:] for x in seq[:,0].tolist()]

def rouge(a,b):
    # Sentence-level ROUGE-L F1, case-sensitive 13a tokens.
    dp=[0]*(len(b)+1)
    for x in a:
        prev=0
        for j,y in enumerate(b,1):
            old=dp[j]
            dp[j]=prev+1 if x==y else max(dp[j],dp[j-1])
            prev=old
    return 2*dp[-1]/max(1,len(a)+len(b))

def metrics(hyp,ref):
    scores={f'BLEU{n}':BLEU(max_ngram_order=n).corpus_score(hyp,[ref]).score for n in (1,2,4)}
    tok=Tokenizer13a()
    scores['ROUGE-L']=100*sum(rouge(tok(a).split(),tok(b).split()) for a,b in zip(hyp,ref))/len(ref)
    return scores

def evaluate(split,tag,k,alpha):
    rows=read(split)
    tok=tokenizer()
    model=load(tag)
    key=f'{tag}_{k}_{alpha}'
    start=time.perf_counter()
    ordered=sorted(rows,key=lambda r:len(r['de']))
    for i in range(0,len(rows),96):
        batch=ordered[i:i+96]
        s=pad_sequence([torch.tensor([1]+tok.encode(r['de'])+[2]) for r in batch],batch_first=True).to(dev)
        out=generate(model,s,k,alpha)
        for r,y in zip(batch,out):
            r['hyp']=tok.decode(y)
    duration=time.perf_counter()-start
    score=metrics([r['hyp'] for r in rows],[r['en'] for r in rows])
    print(split,key,score,flush=True)
    Path(f'results/{split}_{key}.json').write_text(json.dumps(dict(tag=tag,k=k,alpha=alpha,seconds=duration,score=score,rows=rows),ensure_ascii=False,indent=2),'utf8')

if __name__=='__main__':
    for spec in sys.argv[2:]:
        tag,k,alpha=spec.split(',')
        evaluate(sys.argv[1],tag,int(k),float(alpha))
