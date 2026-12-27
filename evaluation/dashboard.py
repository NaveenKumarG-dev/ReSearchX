"""Offline, shareable aggregate charts without questions or model outputs."""

import json

from .qasper import ROOT

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>ResearchX · QASPER benchmark</title>
<style>
body{max-width:960px;margin:5vh auto;padding:0 4%;background:#f3f5f1;color:#143f35;font:16px/1.5 system-ui}
h1,h2{font-family:Georgia;font-weight:400;line-height:1.1;margin:.45em 0}h1{font-size:clamp(32px,6vw,60px)}
section{background:white;border:1px solid #d9e4dc;border-radius:16px;padding:4%;margin:26px 0}
small{font-weight:bold;letter-spacing:.1em}p{color:#49665f}
select{font:inherit;color:inherit;background:white;border:1px solid #aec6c0;border-radius:8px;padding:7px;margin:4px}
.row{display:grid;grid-template-columns: minmax(95px,21%) 1fr 70px;align-items:center;gap:8px;margin:11px 0;font-variant-numeric:tabular-nums}
.track{background:#eff3f1;border-radius:4px}.bar{height:18px;background:#7da89c;border-radius:4px}
strong{text-align:right}label{display:inline-block}
</style><main><small>RESEARCHX &nbsp; / &nbsp; QASPER DEV 0.3</small>
<h1>How well does search find evidence?</h1>
<p>48 papers · 133 questions · 9 configurations · 2 search scopes</p>
<section><h2>Evidence retrieval</h2>
<label>Scope <select id=scope><option value=single>One paper</option><option value=pool>Four papers</option></select></label>
<label>Metric <select id=metric><option value=ndcg10>nDCG@10</option><option value=p1>Precision@1</option><option value=p5>Precision@5</option><option value=r5>Recall@5</option><option value=r10>Recall@10</option><option value=mrr10>MRR@10</option><option value=ms>Median milliseconds</option></select></label>
<div id=chart aria-live=polite></div><p id=note></p></section>
<section id=live hidden><h2>Gemini Ask</h2><p>Eight paired questions. Green shows 14 passages and amber shows six. Support and relevance use a separate model judge.</p>
<div id=answers></div></section>
<p>All scores use the same seeded development sample. See the evaluation report for uncertainty, scoring rules and limitations.</p></main>
<script>
const data=DATA, el=id=>document.getElementById(id);
const labels={baseline:"Hybrid",dense:"Dense",bm25:"BM25",dense2:"Dense ×2",phrase:"Phrase boost",no_penalty:"No penalty",mini:"MiniLM",short:"520 / 80",disjoint:"520 / 0"};
function bar(name,value,max,color,ms=false){
return '<div class=row><span>'+name+'</span><div class=track><div class=bar style="width:'+value/max*100+'%;background:'+color+'"></div></div><strong>'+(ms?value.toFixed(2):(value*100).toFixed(1)+'%')+'</strong></div>'}
function render(){
const key=el('metric').value,ms=key==='ms',entries=Object.entries(data.retrieval[el('scope').value]);
entries.sort((a,b)=>(ms?1:-1)*(a[1][key]-b[1][key]));
const max=ms?Math.ceil(entries.at(-1)[1].ms):1;
el('chart').innerHTML=entries.map(([name,row])=>bar(labels[name],row[key],max,name==='baseline'?'#105544':'#78a99a',ms)).join('');
el('note').textContent=ms?'Lower is faster. Timings include query encoding when applicable.':'Higher is better. Dark green marks the baseline. Scores use unique paragraphs.'}
el('scope').onchange=el('metric').onchange=render;render();
if(data.ask){
el('live').hidden=false;
for(const [key,title] of Object.entries({precision:'Context precision',recall:'Context recall',supported:'Faithfulness',relevant:'Relevance'})){
el('answers').innerHTML+='<b>'+title+'</b>';
for(const [profile,rows] of Object.entries(data.ask)){
const sum=k=>rows.reduce((a,r)=>a+r[k],0),base=profile==='baseline';
el('answers').innerHTML+=bar(base?'14 passages':'6 passages',sum(key)/(['precision','recall'].includes(key)?rows.length:sum('findings')),1,base?'#105544':'#b67224')
}}}
</script></html>"""


def build():
    summary = json.loads((ROOT / "summary.json").read_text())
    html = PAGE.replace(
        "=DATA,", "=" + json.dumps(summary).replace("<", "\\u003c") + ","
    )
    (ROOT / "dashboard.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build()
