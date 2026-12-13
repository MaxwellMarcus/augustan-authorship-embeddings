from run import *

def main():
    torch.set_num_threads(2)
    uniform=np.full((4,4),.25);confident=np.eye(4)
    assert np.allclose(entropy(uniform),1) and np.allclose(entropy(confident),0)
    assert entropy(confident.mean(0)[None,:])[0]>.999 and entropy(confident).mean()==0
    rr=[{'author':f'a{i}','cv_group':f'g{i}','model_text':'a b\nc d','meter':'elegiac'} for i in range(4)]
    assert classification(confident,rr,[f'a{i}' for i in range(4)])['balanced_accuracy']==1
    unknown=[dict(rr[0],author='unknown',cv_group='u'+str(i)) for i in range(4)]
    metrics=novelty(confident,rr,uniform,unknown,.5)
    assert metrics['entropy_novelty_auc']==1 and metrics['word_matched_entropy_ranking_auc']==1
    assert metrics['unknown_rejection_rate']==1 and metrics['known_false_rejection_rate']==0
    assert np.isclose(weights(rr).sum(),1)
    for held in FOLDS:
        _,splits=fold_rows(held);tr=splits['train'];authors=sorted({r['author'] for r in tr});sampler=Sampler(tr,authors,7)
        for _ in range(5):
            ii,y=sampler.sample();rows=[tr[i] for i in ii]
            assert len(ii)==64 and len(set(r['cv_group'] for r in rows))==16
            assert torch.equal(torch.bincount(y),torch.full((4,),16))
            assert all(r['author']==authors[int(label)] and r['author']!=held and r['split']=='train' for r,label in zip(rows,y))
    model=AuthorClassifier();x=torch.randn(64,768);old=x.clone();opt=torch.optim.AdamW(model.parameters(),lr=.001)
    loss=torch.nn.functional.cross_entropy(model(x),torch.arange(64)%4);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters());opt.step();assert torch.equal(x,old)
    p=predict(model,x.numpy());assert np.allclose(p.sum(1),1,atol=1e-6)
    dump(P/'preflight_checks.json',{'entropy_uniform_and_onehot':True,'mean_distribution_does_not_replace_mean_entropy':True,
        'perfect_classification_and_novelty_synthetic_cases':True,'author_poem_balanced_sampler':True,'fold_poem_groups_disjoint':True,
        'head_gradients_finite':True,'inputs_unchanged':True,'probabilities_normalized':True})
    print('All checks passed.')
if __name__=='__main__':main()
