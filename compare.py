"""Reproducible category-personalization and metadata diversity experiment."""
import argparse, csv, hashlib, html, json, math, random
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from fashionai import metrics, selected

MODELS = ['Bestsellers', 'Personalized', 'Attribute diversity', 'Long-tail exposure', 'Combined']

def articles(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'article_id','prod_name','product_type_name','colour_group_name'}.issubset(reader.fieldnames or []):
            raise ValueError('Articles schema is incomplete.')
        return {r['article_id']:(r['prod_name'],r['product_type_name'],r['colour_group_name']) for r in reader}

def load(path, start, end, percent):
    rows=[]; digest=hashlib.sha256(); scanned=0; minimum=None; maximum=None
    # Read raw bytes once to checksum and decode each CSV record (transactions have no multiline fields).
    with path.open('rb') as f:
        header=f.readline(); digest.update(header)
        fields=next(csv.reader([header.decode('utf-8-sig')]))
        indices=[fields.index(x) for x in ['t_dat','customer_id','article_id']]
        for raw in f:
            digest.update(raw); scanned+=1
            r=next(csv.reader([raw.decode('utf-8')]))
            day,user,item=[r[i] for i in indices]
            minimum=day if minimum is None else min(minimum,day)
            maximum=day if maximum is None else max(maximum,day)
            if start <= day < end and selected(user,percent): rows.append((day,user,item))
            if scanned%5000000==0: print(f'Read {scanned:,} transaction rows...',flush=True)
    return rows,{'sha256':digest.hexdigest(),'rows_scanned':scanned,'source_min':minimum,'source_max':maximum}

class Model:
    def __init__(self, rows, metadata, cutoff, lookback=28):
        self.meta=metadata; self.counts=Counter(); self.profiles=defaultdict(Counter); self.history=Counter()
        start=(date.fromisoformat(cutoff)-timedelta(days=lookback)).isoformat()
        for day,user,item in rows:
            if start<=day<cutoff:
                self.counts[item]+=1; self.history[user]+=1
                self.profiles[user][metadata.get(item,('', 'Unknown','Unknown'))[1]]+=1
        if not self.counts: raise ValueError('Empty training window')
        self.ranked=sorted(self.counts,key=lambda i:(-self.counts[i],i))
        self.categories=defaultdict(list)
        for i in self.ranked: self.categories[self.attr(i)[0]].append(i)
        # Head contains the smallest popularity-ranked prefix accounting for >=80% of purchases.
        head=set(); acc=0; total_purchases=sum(self.counts.values())
        for i in self.ranked:
            if acc>=.8*total_purchases: break
            head.add(i); acc+=self.counts[i]
        self.tail=set(self.counts)-head
        self.logmax=math.log1p(max(self.counts.values()))
    def attr(self,item): return self.meta.get(item,('', 'Unknown','Unknown'))[1:]
    def candidates(self,user):
        profile=self.profiles[user]; total=sum(profile.values())
        # Exact top personalized candidates: score is monotonic in popularity within a category.
        pool=set(self.ranked[:120])
        for category in profile:
            pool.update(self.categories[category][:120])
        # Include tail products so tail reranking has opportunities within the shared pool.
        for category,_ in profile.most_common(3):
            pool.update([i for i in self.categories[category] if i in self.tail][:20])
        def score(i):
            pop=math.log1p(self.counts[i])/self.logmax
            return .8*profile[self.attr(i)[0]]/total+.2*pop if total else pop
        scores={i:score(i) for i in pool}
        ranked=sorted(pool,key=lambda i:(-scores[i],i))[:120]
        # Guarantee tail candidates survive the pool truncation, preserving at most 140 items.
        tail=sorted((i for i in pool if i in self.tail),key=lambda i:(-scores[i],i))[:20]
        ranked=list(dict.fromkeys(ranked+tail))
        return ranked,scores
    def recommend(self,user,kind,strength=.2,k=12):
        if kind=='Bestsellers': return self.ranked[:k]
        candidates,scores=self.candidates(user)
        if kind=='Personalized': return sorted(candidates,key=lambda i:(-scores[i],i))[:k]
        chosen=[]; remaining=set(candidates)
        for _ in range(min(k,len(remaining))):
            def objective(i):
                diversity=0 if not chosen else min(distance(self.attr(i),self.attr(j)) for j in chosen)
                tail=float(i in self.tail)
                bonus=diversity if kind=='Attribute diversity' else tail if kind=='Long-tail exposure' else (diversity+tail)/2
                return (1-strength)*scores[i]+strength*bonus
            item=min(remaining,key=lambda i:(-objective(i),i));chosen.append(item);remaining.remove(item)
        return chosen

def distance(a,b): return sum(x!=y for x,y in zip(a,b))/2

def evaluate(model,truth,kind,strength,k=12):
    records=[]; exposed=set(); tails=diversities=slots=0; group=defaultdict(list)
    for user in sorted(truth):
        rec=model.recommend(user,kind,strength,k)
        recall,ndcg=metrics(rec,truth[user],k);records.append(recall)
        exposed.update(rec);tails+=sum(i in model.tail for i in rec);slots+=len(rec)
        pairs=[distance(model.attr(a),model.attr(b)) for n,a in enumerate(rec) for b in rec[n+1:]]
        diversities+=sum(pairs)/len(pairs) if pairs else 0
        n=model.history[user];label='No recent history' if n==0 else '1–5 purchases' if n<=5 else '6+ purchases'
        group[label].append((recall,ndcg))
    n=len(records)
    if not n: raise ValueError('Empty evaluation window')
    return {'recall':sum(records)/n,'ndcg':sum(v[1] for g in group.values() for v in g)/n,
            'coverage':len(exposed)/len(model.counts),'tail_exposure':tails/slots,
            'attribute_diversity':diversities/n,'customers':n,
            'groups':{g:{'customers':len(v),'recall':sum(x[0] for x in v)/len(v)} for g,v in group.items()}},records

def truth_for(rows,start,end):
    out=defaultdict(set)
    for d,u,i in rows:
        if start<=d<end:out[u].add(i)
    return out

def bootstrap_delta(a,b):
    rng=random.Random(42);d=[x-y for x,y in zip(a,b)];n=len(d)
    values=sorted(sum(d[rng.randrange(n)] for _ in range(n))/n for _ in range(300))
    return [values[7],values[292]]

def report(result,out):
    esc=html.escape
    rows=''.join('<tr><td>'+esc(name)+'</td>'+''.join(f'<td>{r[m]:.4f}</td>' for m in ['recall','ndcg','coverage','tail_exposure','attribute_diversity'])+'</tr>' for name,r in result['test'].items())
    bars=''.join(f'<p>{esc(name)}<br><meter min="0" max="{max(r["recall"] for r in result["test"].values())}" value="{r["recall"]}"></meter> {r["recall"]:.4f}</p>' for name,r in result['test'].items())
    groups=''.join(f'<tr><td>{esc(name)}</td><td>{esc(g)}</td><td>{v["customers"]}</td><td>{v["recall"]:.4f}</td></tr>' for name,r in result['test'].items() for g,v in r['groups'].items())
    text='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>FashionAI · Compare recommendations</title><style>body{background:#f4f3ee;color:#203b32;font:16px system-ui;line-height:1.6;margin:0}main{max-width:1150px;margin:auto;padding:40px 24px}h1{font-size:44px;line-height:1.15}section,aside{background:white;padding:24px;border-radius:16px;margin:24px 0}aside{background:#f9e7b7}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:12px;border-bottom:1px solid #ddd}meter{width:75%;height:24px}button{background:#234e3d;color:white;border:0;padding:12px 20px;border-radius:8px;cursor:pointer}.scroll{overflow:auto}small{color:#56695f}</style><main><small>FASHIONAI / EXPERIMENT 02</small><h1>Does personalization help?</h1><p>Compare relevance, product exposure and attribute variety on the same customers.</p><aside>Exploratory historical evaluation. Diversity uses product type and colour—not image embeddings. No sales, satisfaction or causal claims.</aside>'''
    text+='<section><h2>Test results · K = 12</h2><button onclick="document.getElementById(\'definitions\').hidden=!document.getElementById(\'definitions\').hidden">Show / hide metric explanations</button><p id="definitions" hidden>Recall: fraction of later unique purchases retrieved, averaged per customer. NDCG: rank-sensitive relevance. Coverage: recommended products / training catalogue. Tail exposure: fraction of recommendation slots outside the products accounting for 80% of training purchases. Attribute diversity: mean pairwise type/colour difference. All values are fractions, not percentages.</p><div class="scroll"><table><tr><th>Method</th><th>Recall</th><th>NDCG</th><th>Coverage</th><th>Tail exposure</th><th>Attribute diversity</th></tr>'+rows+'</table></div></section>'
    choices=', '.join(f'{name}: {strength:g}' for name,strength in result['selected_strengths'].items() if name not in MODELS[:2])
    text+='<aside><strong>Selected reranking strengths:</strong> '+esc(choices)+'. A zero strength produces the same list as Personalized; identical test scores are not evidence that diversification improved performance.</aside>'
    validation_rows=''.join('<tr><td>'+esc(name)+'</td><td>'+str(strength)+'</td>'+''.join(f'<td>{v[m]:.4f}</td>' for m in ['recall','attribute_diversity','tail_exposure'])+'</tr>' for name,grid in result['validation'].items() for strength,v in grid.items())
    text+='<section><h2>Validation trade-offs</h2><p>Earlier week used to choose settings. The retention threshold is 90% of personalized validation recall.</p><div class="scroll"><table><tr><th>Method</th><th>Strength</th><th>Recall</th><th>Attribute diversity</th><th>Tail exposure</th></tr>'+validation_rows+'</table></div></section>'
    text+='<section><h2>Recall comparison</h2>'+bars+'</section><section><h2>Results by purchase history</h2><div class="scroll"><table><tr><th>Method</th><th>Group</th><th>Customers</th><th>Recall</th></tr>'+groups+'</table></div></section>'
    text+='<section><h2>How this was evaluated</h2><p>Validation: September 9–15, 2020. Test: September 16–22. Each model uses the 28 days preceding its evaluation window. The test period was already inspected for milestone 1, so this is not a pristine final holdout.</p><p>Reranking strength is selected using validation data only: maximize the intended exposure/diversity objective while retaining at least 90% of personalized validation recall. A zero-strength option is included.</p><p>All rerankers share a candidate pool with the personalized model. No-history customers have a popularity-based relevance score; diversified methods can still change their lists. Repeat purchases remain eligible.</p><p>Inspect results.json for the full configuration, checksum, selection grid, group counts and paired bootstrap intervals. The bootstrap only describes customer-sampling uncertainty within this period.</p></section><footer>Built for Aya Mamchouqi · AI-assisted research prototype · No customer identifiers or individual histories exported.</footer></main></html>'
    (out/'comparison.html').write_text(text)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('reports/comparison'));p.add_argument('--sample-percent',type=int,default=10);a=p.parse_args()
    if not 1<=a.sample_percent<=100:p.error('sample-percent must be 1–100')
    meta=articles(a.data_dir/'articles.csv')
    rows,source=load(a.data_dir/'transactions_train.csv','2020-08-12','2020-09-23',a.sample_percent)
    if source['source_min']>'2020-08-12' or source['source_max']<'2020-09-22':raise ValueError('Source does not cover all required dates')
    print('Data ready. Evaluating validation window...',flush=True)
    validation=Model(rows,meta,'2020-09-09');truth=truth_for(rows,'2020-09-09','2020-09-16')
    base,_=evaluate(validation,truth,'Personalized',0)
    grid={}; chosen={}
    for kind in MODELS:
        strengths=[0] if kind in MODELS[:2] else [0,.2,.4]
        grid[kind]={}
        for s in strengths:
            print(f'Validation: {kind}, strength={s}',flush=True)
            grid[kind][s]=evaluate(validation,truth,kind,s)[0]
        feasible=[s for s,r in grid[kind].items() if r['recall']>=.9*base['recall']]
        if kind in MODELS[:2]:chosen[kind]=0
        else:
            def objective(s):
                r=grid[kind][s]
                return r['attribute_diversity'] if kind=='Attribute diversity' else r['tail_exposure'] if kind=='Long-tail exposure' else (r['attribute_diversity']+r['tail_exposure'])/2
            chosen[kind]=max(feasible,key=lambda s:(objective(s),grid[kind][s]['recall'],-s))
    model=Model(rows,meta,'2020-09-16');truth=truth_for(rows,'2020-09-16','2020-09-23');results={};baseline=None
    for kind in MODELS:
        print(f'Test: {kind}',flush=True)
        r,scores=evaluate(model,truth,kind,chosen[kind]);r['strength']=chosen[kind]
        if baseline is None:baseline=scores
        r['recall_delta_vs_bestsellers_ci95']=bootstrap_delta(scores,baseline);results[kind]=r
    result={'source':source,'sample_percent':a.sample_percent,'k':12,'validation':grid,'selected_strengths':chosen,'test':results,'candidate_products':len(model.counts),'unseen_target_fraction':sum(len(v-model.counts.keys()) for v in truth.values())/sum(map(len,truth.values())), 'protocol':'Fixed 28-day lookback; validation 2020-09-09 to 2020-09-16 exclusive; test 2020-09-16 to 2020-09-23 exclusive; candidate 120 + up to 20 tail; base score .8 category frequency + .2 log popularity; grid 0,.2,.4; validation recall retention 90%; seed 42; 300 bootstrap resamples.'}
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'results.json').write_text(json.dumps(result,indent=2));report(result,a.output)
    print(json.dumps(results,indent=2));print('Report:',(a.output/'comparison.html').resolve())

if __name__=='__main__': main()
