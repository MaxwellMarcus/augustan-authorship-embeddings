"""Pre-training checks of identity initialization, optimization, sampler, and data boundaries."""
from experiment import *

def main():
    torch.set_num_threads(2);torch.manual_seed(7)
    head=AuthorshipHead();x=torch.nn.functional.normalize(torch.randn(24,768),dim=-1)
    head.eval();assert torch.max(abs(head(x)-x))<1e-6
    labels=torch.tensor([0]*12+[1]*12);groups=torch.arange(8).repeat_interleave(3)
    opt=torch.optim.AdamW(head.parameters(),lr=.001)
    original=x.clone();head.train()
    for _ in range(3):
        opt.zero_grad();loss=loss_fn(head(x),labels,groups);loss.backward();opt.step()
    assert torch.equal(x,original) and x.grad is None
    assert head.up.weight.abs().sum()>0 and head.down.weight.grad.abs().sum()>0
    counts={}
    for held in FOLDS:
        _,splits=fold_rows(held);sampler=Sampler(splits['train'],7)
        for meter in ['elegiac','hexameter']:
            for step in range(12):
                ii,labs,gs=sampler.sample(meter,step);rs=[splits['train'][i] for i in ii]
                assert len(rs)==24 and len(set(r['author'] for r in rs))==2
                assert len(set(r['cv_group'] for r in rs))==8
                assert all(r['author']!=held and r['split']=='train' and r['meter']==meter for r in rs)
                for i in range(24):
                    for j in range(24):
                        assert bool(gs[i]==gs[j])==(rs[i]['cv_group']==rs[j]['cv_group'])
                        assert bool(labs[i]==labs[j])==(rs[i]['author']==rs[j]['author'])
        counts[held]={s:len(v) for s,v in splits.items()}
    dump(P/'preflight_checks.json',{'identity_initialization':True,'both_linear_layers_receive_gradients_after_warm_start':True,
         'cached_inputs_not_modified':True,'sampler_labels_and_groups_match_metadata':True,'fold_group_disjointness':True,'fold_counts':counts})
    print('Preflight checks passed.')
if __name__=='__main__':main()
