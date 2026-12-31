from pathlib import Path
import html,re
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.units import mm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Preformatted,KeepTogether,PageBreak,Image
ROOT=Path(__file__).resolve().parents[1].parent/'water-v2-phase4'
src=ROOT/'Water_Network_AI_V2_Phase4_Validation_Report.md'; dst=src.with_suffix('.pdf')
for n,f in [('DS','DejaVuSans.ttf'),('DSB','DejaVuSans-Bold.ttf'),('DSM','DejaVuSansMono.ttf')]:
    pdfmetrics.registerFont(TTFont(n,'/usr/share/fonts/truetype/dejavu/'+f))
pdfmetrics.registerFontFamily('DS',normal='DS',bold='DSB',italic='DS',boldItalic='DSB')
navy=colors.HexColor('#112B3A');teal=colors.HexColor('#087E82');gray=colors.HexColor('#536777');rule=colors.HexColor('#DDE5EB')
styles={
'title':ParagraphStyle('title',fontName='DSB',fontSize=26,leading=32,textColor=navy,spaceAfter=12),
'subtitle':ParagraphStyle('subtitle',fontName='DSB',fontSize=15,leading=20,textColor=teal,spaceAfter=15),
'h2':ParagraphStyle('h2',fontName='DSB',fontSize=15,leading=20,textColor=teal,spaceBefore=13,spaceAfter=7,keepWithNext=True),
'h3':ParagraphStyle('h3',fontName='DSB',fontSize=11,leading=15,textColor=navy,spaceBefore=10,spaceAfter=5,keepWithNext=True),
'body':ParagraphStyle('body',fontName='DS',fontSize=9.5,leading=13.6,textColor=navy,spaceAfter=5,splitLongWords=True),
'cell':ParagraphStyle('cell',fontName='DS',fontSize=7.5,leading=10.6,textColor=navy,splitLongWords=True),
'headcell':ParagraphStyle('headcell',fontName='DSB',fontSize=7.6,leading=10.6,textColor=colors.white,splitLongWords=True),
'code':ParagraphStyle('code',fontName='DSM',fontSize=8.0,leading=10.8,textColor=navy,backColor=colors.HexColor('#F2F6F8'),borderPadding=8,spaceBefore=4,spaceAfter=10),
'ref':ParagraphStyle('ref',fontName='DS',fontSize=8.2,leading=11.4,textColor=navy,spaceAfter=5,splitLongWords=True),
}
def markup(s):
    s=html.escape(s.strip())
    s=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s)
    s=re.sub(r'(?<!\*)\*([^*]+)\*',r'<i>\1</i>',s)
    s=re.sub(r'`([^`]+)`',r'<font name="DSM">\1</font>',s)
    return s
def para(s,sty='body'):return Paragraph(markup(s),styles[sty])
full= A4[0]-36*mm
story=[];lines=src.read_text().splitlines();i=0;references=False
while i<len(lines):
    line=lines[i].rstrip()
    if not line:i+=1;continue
    if line.startswith('# '):story.append(para(line[2:],'title'))
    elif line=='<!-- pagebreak -->':story.append(PageBreak())
    elif line.startswith('## '):
        title=line[3:]
        if title.startswith('Phase 4'):story.append(para(title,'subtitle'))
        else:
            if title.startswith('8. Source'):references=True
            story.append(para(title,'h2'))
    elif line.startswith('### '):story.append(para(line[4:],'h3'))
    elif line.startswith('```'):
        buf=[];i+=1
        while i<len(lines) and not lines[i].startswith('```'):buf.append(lines[i]);i+=1
        story.append(Preformatted('\n'.join(buf),styles['code']))
    elif line.startswith('!['):
        m=re.match(r'!\[([^\]]*)\]\(([^)]+)\)',line)
        if not m:raise ValueError("Invalid image markdown")
        image=Image(str(ROOT/m.group(2)))
        image._restrictSize(full,77*mm)
        image.hAlign="CENTER";story.extend([Spacer(1,3),image,Spacer(1,5)])
    elif line.startswith('|'):
        rows=[]
        while i<len(lines) and lines[i].startswith('|'):
            fields=[c.strip() for c in lines[i].strip('|').split('|')]
            if not all(re.fullmatch('[-: ]+',c) for c in fields):rows.append(fields)
            i+=1
        i-=1
        n=len(rows[0]); widths=([.19,.15,.25,.23,.18] if n==5 and rows[0][0]=='Reference' else [.18,.19,.22,.19,.22] if n==5 else [.35,.32,.33] if n==3 else [1/n]*n)
        t=Table([[para(c,'headcell' if j==0 else 'cell') for c in r] for j,r in enumerate(rows)],colWidths=[full*w for w in widths],repeatRows=1,hAlign='LEFT',splitByRow=True)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),navy),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F3F7F9')]),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),1,teal),('GRID',(0,0),(-1,-1),.3,rule),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        story.extend([t,Spacer(1,9)])
    else:
        story.append(para(line,'ref' if references else 'body'))
    i+=1
def page(canvas,doc):
    w,h=A4;canvas.setFillColor(teal);canvas.rect(0,h-6*mm,w,6*mm,fill=1,stroke=0)
    canvas.setFont('DS',7);canvas.setFillColor(gray);canvas.drawString(18*mm,h-12.5*mm,'WATER NETWORK AI ANALYZER   /   PHASE 4 — NUMERICAL VERIFICATION')
    canvas.setStrokeColor(rule);canvas.line(18*mm,16*mm,w-18*mm,16*mm)
    canvas.drawString(18*mm,10.5*mm,'Scientific benchmark checkpoint · 31 December 2026')
    canvas.drawRightString(w-18*mm,10.5*mm,str(doc.page))
doc=SimpleDocTemplate(str(dst),pagesize=A4,rightMargin=18*mm,leftMargin=18*mm,topMargin=18*mm,bottomMargin=20*mm,title='Water Network AI Analyzer V2 — Phase 4 Scientific Validation',author='Technical design prepared for Amir Mohammad Mahmoudian')
doc.build(story,onFirstPage=page,onLaterPages=page)
print(dst)
