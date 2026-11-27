#!/usr/bin/env python3
"""One separately reported fresh-session repeat of the transport-timing failure."""
import os,sys
from pathlib import Path
import rclpy
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from r_prepare import BASE,SOURCE
from b_evaluate import run
if __name__=='__main__':
    out=BASE/'retry';out.mkdir(exist_ok=False);os.symlink(SOURCE/'rephased_m1',out/'rephased_m1',target_is_directory=True)
    rclpy.init(args=[])
    try:run(['R2'],0,False,output_root=out/'evaluation',checkpoints={'R2':BASE/'models/R2/last.pt'})
    finally:rclpy.shutdown()
    import b_analyze
    b_analyze.BASE=out;b_analyze.trajectories()
