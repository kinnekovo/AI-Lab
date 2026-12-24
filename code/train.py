import json, math, random, time, sys
from pathlib import Path
import sentencepiece as sp
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

D,V,H=192,4096,384
dev='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_float32_matmul_precision('high')

def read(split):
    rows=[json.loads(l) for l in Path(f'data/{split}.jsonl').read_text('utf8').splitlines()]
    assert len(rows)==dict(train=29000,val=1014,test=1000)[split]
    return rows

def tokenizer():
    if not Path('models/sp.model').exists():
        sp.SentencePieceTrainer.train(sentence_iterator=(r[k] for r in read('train') for k in ('de','en')),
            vocab_size=V,model_prefix='models/sp',model_type='bpe',pad_id=0,bos_id=1,eos_id=2,unk_id=3,
            normalization_rule_name='identity',shuffle_input_sentence=False,num_threads=1,minloglevel=2)
    return sp.SentencePieceProcessor(model_file='models/sp.model')

def batches(rows,tok,b):
    pairs=[tuple(torch.tensor([1]+tok.encode(r[k])+[2]) for k in ('de','en')) for r in rows]
    pairs.sort(key=lambda p:len(p[0])+len(p[1]))
    return [tuple(pad_sequence(z,batch_first=True).to(dev) for z in zip(*pairs[i:i+b])) for i in range(0,len(rows),b)]

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.ModuleList(nn.Linear(D,D) for _ in range(4))

    def forward(self,x,m,mask=None,causal=False):
        q,k,v=[p(z).view(z.size(0),-1,4,D//4).transpose(1,2) for p,z in zip(self.proj,(x,m,m))]
        out=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal)
        return self.proj[3](out.transpose(1,2).reshape_as(x))

class Block(nn.Module):
    def __init__(self,p,decoder,width):
        super().__init__()
        self.att=Attention()
        if decoder:
            self.cross=Attention()
            self.cn=nn.LayerNorm(D)
        self.n1,self.n2=nn.LayerNorm(D),nn.LayerNorm(D)
        self.drop=nn.Dropout(p)
        self.ff=nn.Sequential(nn.Linear(D,width),nn.GELU(),nn.Dropout(p),nn.Linear(width,D))

    def forward(self,x,mask,m=None):
        y=self.n1(x)
        x=x+self.drop(self.att(y,y,mask if m is None else None,m is not None))
        if m is not None:
            x=x+self.drop(self.cross(self.cn(x),m,mask))
        return x+self.drop(self.ff(self.n2(x)))

class Model(nn.Module):
    def __init__(self,kind,p):
        super().__init__()
        self.kind=kind
        self.emb=nn.Embedding(V,D,padding_idx=0)
        nn.init.normal_(self.emb.weight,std=D**-.5)
        self.drop=nn.Dropout(p)
        if kind.startswith('tf'):
            phase=torch.arange(256)[:,None]*10000**(-torch.arange(0,D,2)/D)
            self.register_buffer('pe',torch.stack((phase.sin(),phase.cos()),-1).flatten(1))
            depth,width=(4,512) if kind=='tf4' else (3,384)
            self.enc=nn.ModuleList(Block(p,False,width) for _ in range(depth))
            self.dec=nn.ModuleList(Block(p,True,width) for _ in range(depth))
            self.en,self.dn=nn.LayerNorm(D),nn.LayerNorm(D)
        else:
            self.enc=nn.GRU(D,H,2,batch_first=True,dropout=p)
            self.dec=nn.GRU(D,H,2,batch_first=True,dropout=p)
            self.head=nn.Linear(H*2,D)
            if kind=='att':
                self.query=nn.Linear(H,H,bias=False)

    def embed(self,t):
        x=self.emb(t)*math.sqrt(D)
        return self.drop(x+self.pe[:t.size(1)] if self.kind.startswith('tf') else x)

    def encode(self,s):
        x=self.embed(s)
        mask=s.ne(0)
        if self.kind.startswith('tf'):
            for block in self.enc:
                x=block(x,mask[:,None,None,:])
            return self.en(x),mask
        m,_=self.enc(x)
        # Gather the last real state before right padding.
        last=m[torch.arange(len(s),device=s.device),mask.sum(1)-1]
        return m,mask,last

    def decode(self,t,state):
        x=self.embed(t)
        m,mask=state[:2]
        if self.kind.startswith('tf'):
            for block in self.dec:
                x=block(x,mask[:,None,None,:],m)
            return self.dn(x)
        last=state[2]
        h,_=self.dec(x,last.unsqueeze(0).repeat(2,1,1))
        c=last[:,None].expand_as(h)
        if self.kind=='att':
            scores=self.query(h)@m.transpose(1,2)/math.sqrt(H)
            self.weights=scores.masked_fill(~mask[:,None],-torch.inf).softmax(-1)
            c=self.weights@m
        return self.drop(self.head(torch.cat([h,c],-1)).tanh())

    def forward(self,s,t):
        z=self.decode(t,self.encode(s))
        return F.linear(z,self.emb.weight)

def train(kind,trainset,valid,epochs,peak,p,tag):
    torch.manual_seed(42)
    random.seed(42)
    model=Model(kind,p).to(dev)
    opt=torch.optim.AdamW(model.parameters(),betas=(.9,.98),weight_decay=.01,fused=dev=='cuda')
    config=dict(kind=kind,epochs=epochs,peak=peak,p=p,tag=tag,params=sum(a.numel() for a in model.parameters()))
    print(config,flush=True)
    best=float('inf')
    step=0
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        start=time.perf_counter()
        total=torch.zeros(3,device=dev)
        for s,t in random.sample(trainset,len(trainset)):
            step+=1
            warm=len(trainset)*2
            lr=peak*min(step/warm,(warm/step)**.5)
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev,dtype=torch.bfloat16,enabled=dev=='cuda'):
                logits=model(s,t[:,:-1])
                y=t[:,1:].flatten()
                loss=F.cross_entropy(logits.flatten(0,1),y,ignore_index=0,label_smoothing=.1)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            n=y.ne(0).sum()
            total+=torch.stack([loss.detach()*n,n,norm])
        loss,count,grad=total.tolist()
        seconds=time.perf_counter()-start
        model.eval()
        with torch.no_grad():
            sums=torch.zeros(2,device=dev)
            for s,t in valid:
                y=t[:,1:].flatten()
                sums[0]+=F.cross_entropy(model(s,t[:,:-1]).flatten(0,1),y,ignore_index=0,reduction='sum')
                sums[1]+=y.ne(0).sum()
            val=(sums[0]/sums[1]).item()
        if val<best:
            best=val
            torch.save(model.state_dict(),f'models/{tag}.pt')
        history.append(dict(epoch=epoch,train=loss/count,val=val,grad=grad/len(trainset),seconds=seconds,lr=lr))
        Path(f'results/{tag}.json').write_text(json.dumps(dict(**config,history=history),indent=2))
        print(tag,epoch,round(loss/count,3),round(val,3),round(seconds,2),flush=True)

if __name__=='__main__':
    tok=tokenizer()
    a,b=[batches(read(k),tok,256) for k in ('train','val')]
    for spec in sys.argv[1:] or ['gru','att','tf']:
        kind,epochs,peak,p,tag=spec.split(',') if ',' in spec else (spec,20,.002,.2,spec)
        train(kind,a,b,int(epochs),float(peak),float(p),tag)


