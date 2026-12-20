"""PyCharm 直接运行可全量复现。命令行可选 --jobs 3。运行会重写对应输出。"""
import subprocess, sys, argparse, os
from pathlib import Path
def main():
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=1)
    args=parser.parse_args()
    os.environ['OPENBLAS_NUM_THREADS']='1'
    import solve_sichuan_v2 as v
    for key in v.CASES:
        v.solve_case(key)
    for file in ['run_evidence','sensitivity','refine','transition','summarize','plots']:
        extra=['--jobs',str(args.jobs)] if file in ['sensitivity','refine'] else []
        subprocess.run([sys.executable,str(root/(file+'.py')),*extra],check=True,cwd=root)
if __name__=='__main__':main()
