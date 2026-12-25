#!/usr/bin/env python3
"""Human audit: pre-aggregation agreement and final majority vote. Python standard library only."""
import csv, sys, math
from collections import Counter
from pathlib import Path
if len(sys.argv)!=2 or sys.argv[1]!='20':
 sys.exit('Usage: python3 analyze_audit.py 20')
scenario=sys.argv[1]
expected={'10':189,'15':99,'20':64}[scenario]
base=Path(__file__).resolve().parent/f'MOE_{scenario}'
Q=('Q1','Q2','Q3')
CAT=('YES','NO','CANNOT_DETERMINE')
REL={'YES':('DESCENDANT','SIBLING_BRANCH','OTHER_ANCESTRY','FAMILY_TYPE_UNCLEAR'),'NO':('UNRELATED',),'CANNOT_DETERMINE':('UNCERTAIN',),'N/A':('N/A',)}
def check_relation(v,where):
 v['Q3_relationship']=norm(v['Q3_relationship'])
 if v['Q3_relationship'] not in REL[v['Q3']]:
  sys.exit(f'{where}: Q3_relationship inconsistent with Q3')
def read(name):
    with (base/name).open(encoding='utf-8-sig', newline='') as f:
        dialect = csv.Sniffer().sniff(
            f.readline(), delimiters=',;'
        )
        f.seek(0)
        return list(csv.DictReader(f, dialect=dialect))
def write(name,rows,fields=None):
 if fields is None: fields=list(rows[0])
 with (base/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def norm(v):
 return v.strip().upper().replace(' ','_').replace('NOT_APPLICABLE','N/A')
m=read('PRIVATE_CASE_MAP.csv'); ids={r['case_id'] for r in m}
assert len(m)==len(ids)==expected
ratings=[]
for name in ('A1.csv','A2.csv','A3.csv'):
 r=read(name); d={v['case_id']:v for v in r}
 if len(r)!=expected or set(d)!=ids:sys.exit(f'{name}: missing/duplicate/extra case IDs')
 for c in m:
  i=c['case_id']; v=d[i]
  if v['target_pid'].strip()!=c['pid'] or v['reference_pid'].strip()!=(c['reference_pid'] or 'N/A'):sys.exit(f'{name}: changed PID or reference in {i}')
  for q in Q:
   v[q]=norm(v[q])
   allowed=('N/A',) if q=='Q3' and not c['reference_pid'] else CAT
   if v[q] not in allowed:sys.exit(f'{name}, {i}, {q}: invalid or blank answer')
  check_relation(v,f'{name}, {i}')
  if not v['action'].strip() or not v['reason'].strip():sys.exit(f'{name}: action/reason missing in {i}')
  if name in ('A1.csv','A3.csv') and not v.get('reason_en','').strip():sys.exit(f'{name}: missing English reason in {i}')
 ratings.append(d)
groups={'ALL':m,**{g:[r for r in m if r['group']==g] for g in ('RECOVERED','REJECTED','BENIGN_CONTROL')},**{g:[r for r in m if r['construct']==g] for g in ('P1','P2','P3','P4','P5')}}
def eligible(rows,q):return [r for r in rows if q!='Q3' or r['reference_pid']]
def agreement():
 out=[]
 for group,rows in groups.items():
  for q in Q:
   values=[[r[c['case_id']][q] for r in ratings] for c in eligible(rows,q)]
   n=len(values)
   if not n:continue
   freq=Counter(v for row in values for v in row)
   pa=sum(sum(row[i]==row[j] for i,j in ((0,1),(0,2),(1,2))) for row in values)/(3*n)
   pe=sum((freq[c]/(3*n))**2 for c in CAT)
   k=(pa-pe)/(1-pe) if not math.isclose(pe,1) else 'UNDEFINED'
   out.append(dict(group=group,question=q,n_cases=n,unanimous_pct=round(100*sum(len(set(row))==1 for row in values)/n,2),pairwise_pct=round(100*pa,2),fleiss_kappa=round(k,4) if isinstance(k,float) else k))
 write('agreement.csv',out)
def counts(name,sets):
 out=[]
 for label,d in sets:
  for group,rows in groups.items():
   for q in Q:
    vs=[d[c['case_id']][q] for c in eligible(rows,q)]
    n=len(vs)
    if not n:continue
    f=Counter(vs)
    out.append(dict(rating=label,group=group,question=q,n=n,YES=f['YES'],NO=f['NO'],CANNOT_DETERMINE=f['CANNOT_DETERMINE'],YES_pct=round(100*f['YES']/n,2),NO_pct=round(100*f['NO']/n,2),CANNOT_DETERMINE_pct=round(100*f['CANNOT_DETERMINE']/n,2)))
 write(name,out)
def relationship_counts(name,sets):
 out=[]
 for label,d in sets:
  for group,rows in groups.items():
   vs=[d[c['case_id']]['Q3_relationship'] for c in eligible(rows,'Q3')]
   if not vs:continue
   f=Counter(vs)
   out.append(dict(rating=label,group=group,n=len(vs),**{r:f[r] for q in CAT for r in REL[q]}))
 write(name,out)
initial=[(f'A{i+1}',d) for i,d in enumerate(ratings)]
agreement(); counts('initial_counts.csv',initial)
relationship_counts('relationship_counts_initial.csv',initial)
# Final decisions are deterministic majority votes over Q1–Q3 only.
# All three original votes are retained. Relationship subtype is not a
# required outcome; no subtype is assigned when there is no majority.
def vote(values):
 f=Counter(values)
 return next((v for v,n in f.items() if n>=2), 'NO_MAJORITY')
majority={}; detail=[]
for c in m:
 i=c['case_id']; row=dict(case_id=i,group=c['group'],construct=c['construct'],target_pid=c['pid'],reference_pid=c['reference_pid'])
 for q in Q:
  vals=[d[i][q] for d in ratings]
  for j,v in enumerate(vals,1):row[f'{q}_A{j}']=v
  row[q]=vote(vals)
  if row[q]=='NO_MAJORITY':sys.exit(f'{i} {q}: no majority; cannot finalize without explicit rule')
 for j,d in enumerate(ratings,1):
  row[f'Q3_relationship_A{j}']=d[i]['Q3_relationship']
 row['Q3_relationship_majority']=vote([d[i]['Q3_relationship'] for d in ratings])
 if row['Q3_relationship_majority'] not in REL[row['Q3']]:
  row['Q3_relationship_majority']='NO_MAJORITY'
 row['aggregation_method']='MAJORITY_VOTE'
 detail.append(row);majority[i]=row
write('majority_votes.csv',detail)
counts('final_counts.csv',[('MAJORITY_VOTE',majority)])
# Generate the manuscript table directly from the final majority counts.
stats={(r['group'],r['question']):r for r in read('final_counts.csv')}
labels=[('P1','Base64 wrapper (P1)'),('P2','Copy loop (P2)'),('P3','Find-exec (P3)'),('P4','Persistence grep (P4)'),('P5','LaZagne uname (P5)'),('RECOVERED','Recovered subtotal'),('REJECTED','Rejected candidates'),('BENIGN_CONTROL','Benign controls')]
lines=['Table 6. Annotation audit results across process groups (majority vote)','| Process group | Sample | Q1 (Y/N/U) | Q2 (Y/N/U) | Q3 (Y/N/U) |','|---|---:|---:|---:|---:|']
for g,label in labels:
 cells=['/'.join(stats[g,q][a] for a in CAT) for q in Q]
 lines.append('| '+' | '.join([label,str(len(groups[g])),*cells])+' |')
lines+=['','Y = Yes; N = No; U = Cannot determine. Q3 excludes seven cases without a reference process.']
(base/'table6.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
# The optional subtype votes are retained in majority_votes.csv; no claim of
# consensus or exact ancestry is made on the basis of these votes.
print('Completed initial agreement and final majority vote for all 64 cases.')
