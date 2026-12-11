"""Build a self-contained UX prototype from the measured neighbor-budget results."""
import argparse
import json
from pathlib import Path


def build(data, output):
    if len(data['weeks']) != 4 or list(data['budgets']) != [0, 3, 6, 12]:
        raise ValueError('Expected the four-week fixed-budget experiment.')
    payload = json.dumps(data['weeks'], separators=(',', ':')).replace('<', '\\u003c')
    page = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FashionAI · Policy Lab</title>
<style>
:root{font-family:system-ui,sans-serif;color:#17352d;background:#f5f2ea}
*{box-sizing:border-box}body{margin:0}main{max-width:1180px;margin:auto;padding:32px 24px 70px}
.eyebrow{letter-spacing:.12em;text-transform:uppercase;font-size:.8rem;color:#55716a}
h1{font-size:clamp(2.5rem,6vw,5rem);line-height:1;margin:14px 0}h2{font-size:1.5rem}
.intro{font-size:1.16rem;max-width:750px}.notice{padding:16px 20px;border-radius:14px;background:#f7e7bc;margin:26px 0}
.layout{display:grid;grid-template-columns:300px 1fr;gap:22px}
.panel{background:#fff;border:1px solid #d8dfd9;border-radius:20px;padding:24px}
label{display:block;font-weight:650;margin:16px 0 8px}select{width:100%;padding:12px;border:1px solid #aabbb3;border-radius:10px;background:#fff;color:#17352d;font:inherit}
select:focus-visible{outline:3px solid #277c64;outline-offset:2px}
.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
.metric{border:1px solid #d8dfd9;border-radius:14px;padding:14px}.metric small{display:block;color:#567168}.metric strong{display:block;font-size:1.7rem}
.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;list-style:none;padding:0}
.cards li{border:1px solid #b3cfc0;border-radius:14px;padding:15px;min-height:106px;background:#e6f3eb}
.cards li.popular{border-color:#d7cfb2;background:#f8f1db}
.cards small{display:block;margin-bottom:12px;color:#4c675c}.cards b{font-size:.92rem}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:.9rem}.dot{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:7px;background:#b3ddc3}.dot.popular{background:#ebd99b}
.foot{line-height:1.6}.foot p{max-width:850px}
@media(max-width:800px){.layout{grid-template-columns:1fr}.cards{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:540px){.metrics{grid-template-columns:1fr}.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
<main>
<div class="eyebrow">FashionAI / interactive research prototype</div>
<h1>Policy Lab</h1>
<p class="intro">A fashion retailer has 12 places to suggest articles. Explore what happened when some places were reserved for articles bought together with a shopper’s recent purchases.</p>
<div class="notice"><b>Research prototype:</b> Cards below show a policy’s <em>maximum allocation</em>, not real products or a specific shopper’s list. Metrics are measured averages from an exploratory historical test. No sales or satisfaction effect was measured.</div>
<div class="layout"><section class="panel" aria-label="Policy controls">
<h2>Choose a policy</h2>
<label for="week">Historical test week</label><select id="week"></select>
<label for="budget">Maximum co-purchase positions</label>
<select id="budget"><option value="0">0 — popular unseen only</option><option value="3">Up to 3 related articles</option><option value="6">Up to 6 related articles</option><option value="12">Up to 12 related articles</option></select>
<p id="meaning" aria-live="polite"></p>
<p>All choices exclude articles the shopper purchased earlier in the available data.</p>
</section><section class="panel" aria-label="Measured outcomes">
<h2>What we measured</h2>
<div class="metrics"><div class="metric"><small>New-item Recall@12</small><strong id="newRecall"></strong></div><div class="metric"><small>Overall Recall@12</small><strong id="overallRecall"></strong></div><div class="metric"><small>Actual related-item share</small><strong id="relatedShare"></strong></div></div>
<p id="comparison" aria-live="polite"></p>
<p class="foot">A recall of 2% means the 12 suggestions contained about 2% of a shopper’s later distinct purchases on average. It does <b>not</b> mean a 2% chance of buying or a 2% increase in sales.</p>
</section></div>
<section class="panel"><h2>The 12 positions</h2><div class="legend"><span><i class="dot"></i>Reserved for a related article</span><span><i class="dot popular"></i>Filled with a popular unseen article</span></div>
<ol id="cards" class="cards" aria-label="Illustrative policy allocation"></ol>
<p>When fewer related articles are available, popularity fills the empty positions. The metric above shows the actual share across evaluated shoppers.</p></section>
<section class="panel foot"><h2>What could you design next?</h2><p>Try different weeks and position limits. Would a shopper understand “related articles”? Would a retailer prefer a policy that retrieves more first-observed purchases, or one that reserves space for variety? These are research and UX questions to test, not outcomes this screen can prove.</p><p>“New” means the article ID was not previously purchased in the provided records. Products have no confirmed stock status here. The four weeks were already explored before this interface was made.</p></section>
</main><script>
const weeks = __DATA__;
const weekSelect = document.getElementById('week');
const budgetSelect = document.getElementById('budget');
const percent = value => (value * 100).toFixed(2) + '%';
weeks.forEach((week,index) => {
  const option = document.createElement('option');
  option.value = index;
  option.textContent = week.test_start;
  weekSelect.append(option);
});
function render(){
  const week = weeks[Number(weekSelect.value)];
  const budget = Number(budgetSelect.value);
  const selected = week.policies[String(budget)];
  const popular = week.policies['0'];
  document.getElementById('newRecall').textContent = percent(selected.new_recall_macro);
  document.getElementById('overallRecall').textContent = percent(selected.overall_recall_macro);
  document.getElementById('relatedShare').textContent = percent(selected.neighbor_slot_share);
  document.getElementById('meaning').textContent = budget === 0
    ? 'All 12 positions use popular articles the shopper has not bought before.'
    : 'Up to ' + budget + ' positions use articles related through past co-purchases.';
  const delta = (selected.new_recall_macro - popular.new_recall_macro) * 100;
  document.getElementById('comparison').textContent = budget === 0
    ? 'This is the popularity-only reference for the selected week.'
    : 'Compared with popularity only: ' + (delta >= 0 ? '+' : '') + delta.toFixed(2) + ' percentage points of new-item recall in this week.';
  const cards = document.getElementById('cards');
  cards.replaceChildren();
  for(let i=0;i<12;i++){
    const li = document.createElement('li');
    const related = i < budget;
    if(!related) li.className = 'popular';
    const index = document.createElement('small');
    index.textContent = 'Position ' + (i+1);
    const label = document.createElement('b');
    label.textContent = related ? 'Related article, if available' : 'Popular unseen article';
    li.append(index,label);
    cards.append(li);
  }
}
weekSelect.addEventListener('change',render);
budgetSelect.addEventListener('change',render);
render();
</script></html>""".replace('__DATA__', payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('reports/neighbor_budget/results.json'))
    parser.add_argument('--output', type=Path, default=Path('reports/policy_lab.html'))
    args = parser.parse_args()
    build(json.loads(args.results.read_text(encoding='utf-8')), args.output)
    print('Prototype:', args.output.resolve())


if __name__ == '__main__':
    main()
