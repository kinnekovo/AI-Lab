"""Sanity checks for causal decoding, source masking and metric conventions."""
from evaluate import *
from train import batches
from math import isclose

tok=tokenizer()
s,t=batches(read('val')[:5],tok,5)[0]
for tag in ('gru','att','tf','tf4'):
    model=load(tag)
    with torch.no_grad():
        a=model(s,t[:,:5])
        b=model(F.pad(s,(0,4)),t[:,:8])[:,:5]
        torch.testing.assert_close(a,b,atol=.003,rtol=.003)
        if tag=='att':
            w=model.weights
            assert w.masked_select(F.pad(s,(0,4)).eq(0)[:,None]).abs().max()==0
            torch.testing.assert_close(w.sum(-1),torch.ones_like(w.sum(-1)))
    print(tag,'ok')
assert all(isclose(v,100) for v in metrics(['One two three four'],['One two three four']).values())
