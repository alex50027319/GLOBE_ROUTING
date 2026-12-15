"""Render the Korean research report and its offline HTML copy."""
import json
import base64
from pathlib import Path
from playwright.sync_api import sync_playwright
import pymupdf
from .figures import table, F, BUDGET, LABEL, OUT
from .evaluate import check, old

def comparator(split):
    m=table('metrics')
    m=m[m.split==split].set_index('policy')
    html='<table><thead><tr><th>방법</th><th>DDR %</th><th>PDR %</th><th>평균 ms</th><th>p95 ms</th><th>홉</th><th>전달 mJ</th><th>정시 mJ</th><th>kbit/J</th></tr></thead><tbody>'
    for k in BUDGET:
        r=m.loc[k]
        c='active' if k=='expanded_tuned' else 'base' if k in ('expanded_v1','expanded_rule') else ''
        html+=f'<tr class="{c}"><td>{LABEL[k]}</td><td>{r.ddr:.3f}</td><td>{r.pdr:.3f}</td><td>{r.delay_ms:.2f}</td><td>{r.p95_ms:.0f}</td><td>{r.hops:.2f}</td><td>{r.radio_per_delivery:.2f}</td><td>{r.radio_per_ontime:.2f}</td><td>{r.good_bits_per_j/1000:.2f}</td></tr>'
    return html+'</tbody></table>'

def main():
    check()
    for path,h in json.loads((OUT/'manifest.json').read_text()).items():
        if old.digest(OUT/path)!=h: raise ValueError(path)
    m=table('metrics')
    for s,d in [('regular',83.3296875),('stress',73.653125)]:
        if abs(m[(m.split==s)&(m.policy=='expanded_tuned')].ddr.iloc[0]-d)>1e-6:
            raise ValueError('Review the dated narrative before updating the report.')
    doc=Path(__file__).with_name('template.html').read_text(encoding='utf8')
    for name in ['selection','shared_pool','deadline','ablation','energy','power_check','asymmetry','papers','followup']:
        img=base64.b64encode((F/(name+'.svg')).read_bytes()).decode()
        doc=doc.replace('{{'+name+'}}',f'<img alt="{name}" src="data:image/svg+xml;base64,{img}">')
    for split in ('regular','stress'):
        doc=doc.replace('{{'+split+'}}',comparator(split))
    total=doc.count('<section>')
    for i in range(total):
        foot=f'<footer><span>GLOBE ROUTING　　 /　　 ECHO-CDF　　 •　　 2026.12.15</span><span>RADIO ENERGY AND DELIVERY　　　 {i+1:02d}　/　{total:02d}</span></footer>'
        doc=doc.replace('</section>',foot+'</paged>',1)
    doc=doc.replace('</paged>','</section>')
    assert '{{' not in doc
    html=OUT/'report.html'
    html.write_bytes(doc.encode('utf8'))
    pdf=Path('output/pdf/EchoCDF-Energy.pdf')
    pdf.parent.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        try:browser=pw.chromium.launch(channel='chrome')
        except Exception:browser=pw.chromium.launch()
        page=browser.new_page()
        page.goto(html.resolve().as_uri(),wait_until='load')
        page.emulate_media(media='print')
        page.evaluate('document.fonts.ready')
        assert page.evaluate('Array.from(document.images).every(x=>x.complete && x.naturalHeight>0)')
        gaps=page.locator('section').evaluate_all("""all=>all.map(x=>{
            let f=x.querySelector('footer');
            return Math.floor(f.getBoundingClientRect().top-f.previousElementSibling.getBoundingClientRect().bottom)
        })""")
        print('Bottom clearance',gaps)
        page.pdf(path=str(pdf),prefer_css_page_size=True,print_background=True)
        browser.close()
    with pymupdf.open(pdf) as doc:
        print('PDF',len(doc),'pages,',sum(len(p.get_links()) for p in doc),'links')
        assert len(doc)==total and all(len(p.get_text())>140 for p in doc)
        assert '전달' in doc[0].get_text()
    assert min(gaps)>0

if __name__=='__main__':main()
