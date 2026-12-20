"""二轮加密。与主扫描同一模型和口径，仅增加新点。"""
from sensitivity import DEFAULT,solve,summarize,ROOT,set_out,ProcessPoolExecutor,hashlib,json,pd,argparse
from shutil import copytree
def fine_grid():
    for g,field,levels,updates in [
        ('扩容比例','alpha',[.46,.47,.48,.49],{}),
        ('同量峰值','peak',[p/100 for p in range(231,240)],{'curve':'等量','alpha':.25}),
        ('加班单价','fee',[p/10 for p in range(21,41) if p%5],{})]:
        for x in levels:
            for allow in [False,True]:
                c={**DEFAULT,**updates,field:x,'add':allow}
                key='S'+hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()[:10]
                yield dict(group=g,level=x,key=key,**c)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=1)
    opts=parser.parse_args()
    path=ROOT/'refine_out'
    copytree(ROOT/'data',path/'data',dirs_exist_ok=True)
    rows=list(fine_grid())
    jobs={r['key']:{k:r[k] for k in DEFAULT} for r in rows}
    with ProcessPoolExecutor(max_workers=max(1,opts.jobs),initializer=set_out,initargs=(path,)) as pool:
        answer=[]
        for n,r in enumerate(pool.map(solve,jobs.items()),1):
            answer.append(r)
            print(n,len(jobs),r['key'],r['状态'],r.get('总成本',''),flush=True)
    summarize(pd.DataFrame(answer),rows,path)
