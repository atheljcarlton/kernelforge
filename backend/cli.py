"""Machine-readable and shell-friendly benchmark CLI."""
import argparse
import json
from .core import execute, environment, PRESETS


def main():
    p=argparse.ArgumentParser(description="KernelForge GPU benchmark")
    p.add_argument("--preset",choices=PRESETS,default="quick")
    p.add_argument("--iterations",type=int,default=30)
    p.add_argument("--audit",action="store_true")
    args=p.parse_args()
    if args.audit:
        print(json.dumps(environment(),indent=2));return
    result=execute(args.preset,args.iterations)
    print(json.dumps(result,indent=2))
    if not result["all_correct"]:raise SystemExit(2)

if __name__=="__main__":main()
