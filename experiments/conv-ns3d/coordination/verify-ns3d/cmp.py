import json,re,sys
M=open("/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-12-17-conv-ns3d/experiments/conv-ns3d/v2/MATCHES.md").read()
mine=json.load(open(sys.argv[1]))
rep=[]
sec=None
for line in M.splitlines():
    m=re.match(r"## \$(\d+)\^3\$ · every (0\.0\d)",line)
    if m: sec=(int(m.group(1)),m.group(2)); continue
    if sec and line.startswith("| ") and re.match(r"\| \d",line):
        c=[x.strip() for x in line.strip("|").split("|")]
        e1=float(c[10].split()[0]); a1=float(c[11].split()[0]); ci=c[10][c[10].index("["):]
        rep.append((sec,c[0],c[1],c[4],e1,a1,ci,c[9]))
print(len(rep),len(mine))
bad=0
for r,(sec,w,s,stat,e1,a1,ci,sol) in zip(mine,rep):
    assert r["grid"]==sec[0] and r["stat"]==stat
    me=round(r["e1"][3],3); ma=round(r["a1"][3],3)
    tag="" if (me==e1 and ma==a1) else "  <-- MISMATCH"
    if tag: bad+=1
    myci="" if "ci" not in r else f"[{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] lost={r['ci'][2]}"
    print(sec,w,s,stat,"rep",e1,a1,ci,sol,"| mine",me,ma,r["e1"][0],myci,tag)
print("mismatches",bad)
