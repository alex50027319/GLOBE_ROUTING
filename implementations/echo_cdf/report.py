"""Publish the dated experiment snapshot as standalone HTML and vector PDF."""
from pathlib import Path
from base64 import b64encode
import json
from playwright.sync_api import sync_playwright
from .figures import OUT,F,read,NAMES
from .experiment import digest

HERE=Path(__file__).parent
PDF=Path('output/pdf/EchoCDF.pdf')

def figure(name):
    svg=(F/(name+'.svg')).read_bytes()
    return f'<img alt="{name}" src="data:image/svg+xml;base64,{b64encode(svg).decode()}">'

def numbers():
    m=read('metrics').query("split=='test'").sort_values('ddr',ascending=False)
    t='<table><thead><tr><th>정책</th><th>DDR %</th><th>PDR %</th><th>평균 ms</th><th>p95 ms</th><th>홉</th><th>제어 B</th><th>송신 B</th><th>정시 1건당 B</th></tr></thead><tbody>'
    for r in m.itertuples():
        c='active' if r.policy=='cdf1' else 'base' if r.policy in ['stop','rule1'] else ''
        t+=f'<tr class="{c}"><td>{NAMES[r.policy]}</td><td>{r.ddr:.3f}</td><td>{r.pdr:.3f}</td><td>{r.delay_ms:.2f}</td><td>{r.p95_ms:.0f}</td><td>{r.success_hops:.2f}</td><td>{r.control_bytes:,.1f}</td><td>{r.tx_total_bytes:,.1f}</td><td>{r.tx_per_ontime:,.1f}</td></tr>'
    return t+'</tbody></table>'

def main():
    for k,v in json.loads((OUT/'data_sha.json').read_text()).items():
        if digest(OUT/k)!=v: raise ValueError(f'Input changed: {k}')
    # Narrative is a dated interpretation, not an automatic claim for future data.
    m=read('metrics').set_index(['split','policy'])
    for s,p,expected in [('test','cdf1',78.0578125),('test','stop',74.5234375),
                         ('test','rule1',77.8671875),('shift','cdf1',58.696875)]:
        if abs(m.loc[(s,p),'ddr']-expected)>1e-6:
            raise ValueError('Update the dated discussion before republishing changed results.')
    doc=(HERE/'report_template.html').read_text(encoding='utf8')
    for n in ('delivery','paired','deadlines','learning','resources','robustness','traces'):
        doc=doc.replace('{{'+n+'}}',figure(n))
    doc=doc.replace('{{numbers}}',numbers())
    count=doc.count('<section>')
    for n in range(1,count+1):
        doc=doc.replace('</section>',f'<footer><span>GLOBE ROUTING　/　ECHO-CDF　　 2026.12.15</span><span>UAV PACKET ROUTING　　 {n:02d} / {count:02d}</span></footer></page>',1)
    doc=doc.replace('</page>','</section>')
    target=OUT/'report.html'
    target.write_text(doc,encoding='utf8')
    PDF.parent.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        try: browser=pw.chromium.launch(channel='chrome')
        except Exception: browser=pw.chromium.launch()
        page=browser.new_page()
        page.goto(target.resolve().as_uri(),wait_until='load')
        page.emulate_media(media='print')
        page.evaluate('document.fonts.ready')
        assert page.evaluate('Array.from(document.images).every(x=>x.complete && x.naturalHeight>0)')
        gaps=page.locator('section').evaluate_all("""els=>els.map(e=>{
        let f=e.querySelector('footer');
        return Math.round(f.getBoundingClientRect().top-f.previousElementSibling.getBoundingClientRect().bottom)})""")
        print('Footer clearance (px)',gaps)
        page.pdf(path=str(PDF),print_background=True,prefer_css_page_size=True)
        browser.close()
    import pymupdf
    with pymupdf.open(PDF) as pdf:
        print(len(pdf),'pages,',sum(len(p.get_links()) for p in pdf),'links')
        assert len(pdf)==count and all(len(page.get_text())>140 for page in pdf)
    assert min(gaps)>0

if __name__=='__main__':main()
