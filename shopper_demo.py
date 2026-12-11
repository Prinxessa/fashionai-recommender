"""Build a fictional shopper preview using real H&M article metadata and trained co-purchases."""
import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

from compare import articles, load
from copurchase_evaluation import CoPurchaseModel


CUTOFF = '2020-09-16'
BUDGETS = (0, 3, 6, 12)
TYPES = ('Jacket', 'Trousers', 'Dress')


def make_scenarios(model, metadata):
    scenarios = []
    for kind in TYPES:
        seed = next(
            (item for item in model.ranked
             if model.attr(item)[0] == kind and len(model.neighbors.get(item, ())) >= 12),
            None,
        )
        if seed is None:
            raise ValueError(f'No suitable {kind} seed in the sampled training period.')
        demo_key = f'fictional_{kind.lower()}'
        purchased_on = (date.fromisoformat(CUTOFF) - timedelta(days=3)).isoformat()
        model.last_purchase[demo_key] = {seed: purchased_on}
        model.all_history[demo_key] = {seed: purchased_on}
        name, product_type, colour = metadata[seed]
        scenario = {
            'label': f'Recent {kind.lower()} purchase',
            'seed': {'id': seed, 'name': name, 'type': product_type, 'colour': colour},
            'policies': {},
        }
        for budget in BUDGETS:
            items = []
            for item, origin in model.recommend_with_sources(demo_key, neighbor_budget=budget):
                prod_name, item_type, item_colour = metadata.get(item, (item, 'Unknown', 'Unknown'))
                items.append({
                    'id': item,
                    'name': prod_name,
                    'type': item_type,
                    'colour': item_colour,
                    'source': origin,
                })
            if len(items) != 12 or len({item['id'] for item in items}) != 12:
                raise ValueError(f'Expected 12 distinct recommendations for {kind}, budget {budget}.')
            if any(item['id'] == seed for item in items):
                raise ValueError('A previously bought seed appeared in recommendations.')
            scenario['policies'][str(budget)] = items
        scenarios.append(scenario)
    return scenarios


def build_page(payload, output):
    data = json.dumps(payload, separators=(',', ':')).replace('<', '\\u003c')
    page = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FashionAI · Shopper preview</title>
<style>
:root{font-family:system-ui,sans-serif;background:#f5f2ea;color:#17352d}*{box-sizing:border-box}
body{margin:0}main{max-width:1200px;margin:auto;padding:32px 24px 70px}
.eyebrow{text-transform:uppercase;letter-spacing:.12em;font-size:.8rem;color:#567168}
h1{font-size:clamp(2.6rem,6vw,5rem);line-height:1;margin:14px 0}h2{font-size:1.5rem}
.intro{max-width:850px;font-size:1.17rem;line-height:1.5}
.notice{background:#f7e7bc;border-radius:14px;padding:17px 20px;margin:24px 0}
.toolbar{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;background:white;border:1px solid #d8dfd9;padding:22px;border-radius:20px}
label{display:block;font-weight:650;margin-bottom:8px}select{width:100%;padding:12px;border:1px solid #aabbb3;border-radius:10px;font:inherit;color:inherit;background:white}
select:focus-visible{outline:3px solid #277c64;outline-offset:2px}
.seed{border-left:4px solid #41876d;padding:14px 18px;background:white;margin:24px 0;border-radius:0 12px 12px 0}
.seed small{display:block;color:#58736b}.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:15px;list-style:none;padding:0}
.card{background:white;border:1px solid #d8dfd9;border-radius:17px;overflow:hidden;display:flex;flex-direction:column}
.visual{height:130px;background:linear-gradient(135deg,#e9eee4,#d6e4d6);display:flex;align-items:center;justify-content:center;text-align:center;padding:14px;color:#426451;font-weight:700}
.popular .visual{background:linear-gradient(135deg,#f7f1df,#ecdfb9);color:#756746}
.content{padding:17px;flex:1;display:flex;flex-direction:column;gap:8px}
.content small{color:#61776d}.content h3{font-size:1.04rem;line-height:1.2;margin:0;overflow-wrap:anywhere}
.tag{font-size:.78rem;font-weight:700;padding:5px 9px;border-radius:40px;background:#e6f4ea;align-self:start}
.popular .tag{background:#f8f0d9}
.reason{font-size:.86rem;line-height:1.4;margin-top:auto;color:#3a594c}
.foot{background:white;border:1px solid #d8dfd9;border-radius:17px;padding:22px;line-height:1.6}
.foot p{max-width:850px}a{color:#1f6750}
@media(max-width:900px){.cards{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:620px){.toolbar{grid-template-columns:1fr}.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style><main>
<div class="eyebrow">FashionAI / shopper experience concept</div>
<h1>Discover your next find.</h1>
<p class="intro">Choose an example shopping history and see how the same recommendation algorithm fills 12 product positions. Every article name and attribute below comes from the H&amp;M catalogue.</p>
<div class="notice"><b>Fictional shopper scenarios.</b> These are real historical article names and model-generated rankings, but the shoppers are invented. There are no product photos, stock levels, prices, or live purchases. This page does not show a real customer's history.</div>
<section class="toolbar" aria-label="Preview controls"><div><label for="profile">Example recent purchase</label><select id="profile"></select></div><div><label for="budget">Maximum related-article positions</label><select id="budget"><option value="0">0 — popular unseen only</option><option value="3">Up to 3</option><option value="6">Up to 6</option><option value="12">Up to 12</option></select></div></section>
<section id="seed" class="seed" aria-live="polite"></section>
<h2>Suggested articles</h2><p id="count" aria-live="polite"></p>
<ol class="cards" id="cards" aria-label="Twelve product recommendations"></ol>
<section class="foot"><h2>What does “because of your purchase” mean?</h2>
<p>A related article appeared in the same-day purchase baskets as the example article in the sampled training records. A popular article had many purchases in the prior 28 days. The example article ID itself is removed from recommendations. Different article IDs can share a product name, so another variant of the same named product may still appear. This is a simplified explanation of the candidate source, not a guarantee that two articles make an outfit or that the shopper would buy them.</p>
<p>Training uses August 19–September 15, 2020 transactions from a deterministic 10% customer sample. The fictional purchase is placed three days before the September 16 cutoff. No shopper identifiers are exported. For measured historical outcomes, open the separate <a href="policy_lab.html">Policy Lab</a>.</p></section>
</main><script>
const scenarios = __DATA__;
const profile = document.getElementById('profile');
const budget = document.getElementById('budget');
scenarios.forEach((scenario,index)=>{
 const option=document.createElement('option');option.value=index;option.textContent=scenario.label;profile.append(option);
});
function render(){
 const scenario=scenarios[Number(profile.value)];
 const items=scenario.policies[budget.value];
 const seed=document.getElementById('seed');
 seed.replaceChildren();
 const caption=document.createElement('small');caption.textContent='Fictional recent purchase';
 const title=document.createElement('b');title.textContent=scenario.seed.name+' · '+scenario.seed.type+' · '+scenario.seed.colour;
 seed.append(caption,title);
 const count=items.filter(item=>item.source==='co_purchase').length;
 document.getElementById('count').textContent=count+' of 12 came from co-purchase relationships; '+(12-count)+' from popularity.';
 const cards=document.getElementById('cards');cards.replaceChildren();
 items.forEach((item,index)=>{
   const related=item.source==='co_purchase';
   const li=document.createElement('li');li.className='card'+(related?'':' popular');
   const visual=document.createElement('div');visual.className='visual';visual.textContent=item.type;
   const content=document.createElement('div');content.className='content';
   const position=document.createElement('small');position.textContent='Position '+(index+1)+' · '+item.id;
   const name=document.createElement('h3');name.textContent=item.name;
   const colour=document.createElement('small');colour.textContent=item.colour;
   const tag=document.createElement('span');tag.className='tag';tag.textContent=related?'Related article':'Popular unseen article';
   const reason=document.createElement('div');reason.className='reason';
   reason.textContent=related
     ? 'Appeared in same-day baskets with the example purchase.'
     : 'Popular in the sampled training period; not in this fictional shopper’s history.';
   content.append(position,name,colour,tag,reason);li.append(visual,content);cards.append(li);
 });
}
profile.addEventListener('change',render);
budget.addEventListener('change',render);
render();
</script></html>""".replace('__DATA__', data)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('reports/shopper_demo.html'))
    args = parser.parse_args()
    start = (date.fromisoformat(CUTOFF) - timedelta(days=28)).isoformat()
    rows, source = load(args.data_dir / 'transactions_train.csv', start, CUTOFF, 10)
    if source['source_min'] > start or source['source_max'] < CUTOFF:
        raise ValueError('Source does not cover the required training and test boundary.')
    metadata = articles(args.data_dir / 'articles.csv')
    model = CoPurchaseModel(rows, metadata, CUTOFF, {})
    scenarios = make_scenarios(model, metadata)
    build_page(scenarios, args.output)
    print('Fictional shopper preview:', args.output.resolve())
    print('Scenario types:', ', '.join(item['seed']['type'] for item in scenarios))


if __name__ == '__main__':
    main()
