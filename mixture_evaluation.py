"""Validation-selected mixture of recent repeats and unpurchased articles."""
import argparse
import hashlib
import html
import json
import math
from pathlib import Path
from compare import articles, truth_for, bootstrap_delta
from discovery_evaluation import load_history, evaluate_segments
from rolling_evaluation import RollingModel, METHODS

OPTIONS = ['Recent repeats'] + [f'Mix {n} {ranker}' for n in [0,3,6,9,12] for ranker in ['popular','personal']]

class MixtureModel(RollingModel):
    def __init__(self, rows, metadata, cutoff, history):
        super().__init__(rows, metadata, cutoff)
        self.full_history = history
        self.cutoff = cutoff
        self.pool_cache = {}

    def pools(self, user):
        if user in self.pool_cache:
            return self.pool_cache[user]
        old = {i for i,d in self.full_history[user].items() if d < self.cutoff}
        recent = self.last_purchase.get(user,{})
        repeats = sorted(recent,key=lambda i:(-int(recent[i].replace('-','')),i))[:12]
        new_popular = [i for i in self.ranked if i not in old][:12]
        profile = self.profiles[user]; total = sum(profile.values())
        # Full training catalogue scoring avoids truncating away unpurchased options.
        if total:
            def score(i):
                return .8*profile[self.attr(i)[0]]/total + .2*math.log1p(self.counts[i])/self.logmax
            # Within a category score increases with popularity. Its first 12 eligible
            # items suffice for the overall top 12; this is exact for this score.
            candidates=[]
            for items in self.categories.values():
                count=0
                for item in items:
                    if item not in old:
                        candidates.append(item);count+=1
                        if count==12:break
            new_personal = sorted(candidates,key=lambda i:(-score(i),i))[:12]
        else:
            new_personal = new_popular
        self.pool_cache[user]=(repeats,new_popular,new_personal)
        return self.pool_cache[user]

    def recommend(self,user,kind,strength=0,k=12):
        if not kind.startswith('Mix '):
            return super().recommend(user,kind,strength,k)
        _,amount,ranker=kind.split();amount=int(amount)
        repeats,popular,personal=self.pools(user)
        new=popular if ranker=='popular' else personal
        # Requested repeat slots are a maximum, not a promise. New candidates fill gaps.
        result=repeats[:min(amount,k)]
        result+=new[:k-len(result)]
        # If new catalogue is exhausted, backfill with remaining recent items.
        result+=[i for i in repeats if i not in result][:k-len(result)]
        return result


def choose(validation):
    floor=.9*validation['Recent repeats']['overall_recall']
    feasible=[m for m in OPTIONS if validation[m]['overall_recall'] >= floor]
    # Baseline itself is always feasible. Prefer it on a complete tie.
    selected=max(feasible,key=lambda m:(validation[m]['segments']['new']['macro_recall'] or 0,
                                        validation[m]['overall_recall'],m=='Recent repeats',-OPTIONS.index(m)))
    return selected,floor


def report(r,path):
    def table(scores):
        out='<div style="overflow:auto"><table><tr><th>Method</th><th>Overall recall</th><th>Repeat recall</th><th>New recall</th><th>New recommendation slots</th></tr>'
        for name,v in scores.items():
            values=[v['overall_recall'],v['segments']['repeat']['macro_recall'],v['segments']['new']['macro_recall'],v['new_recommendation_slot_share']]
            out+='<tr><td>'+html.escape(name)+'</td>'+''.join('<td>'+('N/A' if x is None else f'{x:.2%}')+'</td>' for x in values)+'</tr>'
        return out+'</table></div>'
    text='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FashionAI: mixed recommendations</title><style>body{font:17px system-ui;line-height:1.6;background:#f4f3ee;color:#203b32}main{max-width:1100px;margin:auto;padding:30px}section{background:white;border-radius:16px;padding:24px;margin:20px 0}td,th{padding:12px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;width:100%}aside{background:#f9e7b7;padding:20px}</style><main><h1>Familiar purchases and new options</h1><aside>Exploratory pilot on previously inspected weeks. No causal discovery or sales claims.</aside>'''
    text+='<section><h2>Selection</h2><p>Selected on September 9–15: <b>'+html.escape(r['selected'])+'</b>.</p><p>Maximize new-target recall while retaining at least 90% of the recent-repeat baseline’s overall validation recall. This threshold is a design choice, not a business requirement.</p><p>Mix N means up to N of 12 slots for recent repeats. Remaining slots use previously unpurchased articles ranked by popularity or the existing category score. If fewer repeats exist, new articles fill the slots. Repeat candidates appear first.</p></section>'
    text+='<section><h2>Validation: September 9–15</h2>'+table(r['validation'])+'</section><section><h2>Test: September 16–22</h2>'+table(r['test'])+'</section><section><h2>Interpretation</h2><p>Conditional repeat and new recalls have different denominators and cannot be added. New is relative to all observed earlier article purchases; recommendations still draw from the previous 28-day training catalogue. No weights or settings were chosen using the test results.</p><p>The JSON includes target counts, additive overall-recall contributions and paired customer-bootstrap intervals. This pilot does not establish robustness across weeks. Comparing filtered-popular and filtered-personal variants helps distinguish slot allocation from category scoring.</p></section></main></html>'
    path.write_text(text)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('reports/mixture'));a=p.parse_args()
    rows,history,source=load_history(a.data_dir/'transactions_train.csv');meta=articles(a.data_dir/'articles.csv')
    model=MixtureModel(rows,meta,'2020-09-09',history);truth=truth_for(rows,'2020-09-09','2020-09-16')
    validation={}
    for kind in OPTIONS:
        print('Validation:',kind,flush=True)
        validation[kind]=evaluate_segments(model,truth,history,'2020-09-09',kind)[0]
    selected,floor=choose(validation)
    print('Selected:',selected,flush=True)
    del model
    model=MixtureModel(rows,meta,'2020-09-16',history);truth=truth_for(rows,'2020-09-16','2020-09-23')
    test={};vectors={}
    for kind in dict.fromkeys(METHODS+[selected]):
        print('Test:',kind,flush=True)
        test[kind],vectors[kind]=evaluate_segments(model,truth,history,'2020-09-16',kind)
    differences={}
    for segment in ['overall','repeat','new','new_recent_history']:
        x,y=vectors[selected][segment],vectors['Recent repeats'][segment]
        differences[segment]={'mean':sum(x)/len(x)-sum(y)/len(y) if x else None,'ci95':bootstrap_delta(x,y) if x else None}
    r={'source':source,'sample_percent':10,'k':12,'validation_period':['2020-09-09','2020-09-16'],
       'test_period':['2020-09-16','2020-09-23'],'date_rule':'end exclusive; 28-day ranking history; all earlier history for repeat/new labels',
       'selected':selected,'validation_recall_floor':floor,'validation':validation,'test':test,
       'selected_minus_recent_repeat':differences,'bootstrap':{'resamples':300,'seed':42},
       'code_sha256':{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ['mixture_evaluation.py','discovery_evaluation.py','rolling_evaluation.py','compare.py','fashionai.py']}}
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'results.json').write_text(json.dumps(r,indent=2));report(r,a.output/'report.html')
    print('RESULT',selected,json.dumps({k:{'overall':v['overall_recall'],'new':v['segments']['new']['macro_recall'],'repeat':v['segments']['repeat']['macro_recall']} for k,v in test.items()}))
    print('DIFFERENCES',json.dumps(differences))

if __name__=='__main__':main()
