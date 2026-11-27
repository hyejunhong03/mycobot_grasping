"""Separate artifacts/protocol for corrected C3bR1 timing and reconstruction."""
import argparse
import e4_c3b_report as report
ROOT=report.A/'e4_c3b_r1_20261125'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['readiness','controller','preflight','report']);a=p.parse_args()
    ROOT.mkdir(exist_ok=True)
    if a.mode=='readiness':
        import e4_c3b_readiness as traces
        import e4_c3b_fresh_readiness as fresh
        traces.OUT=ROOT;traces.run()
        fresh.run(reuse=True,refine=True)
    else:
        report.OUT=ROOT;report.VARIANT='C3bR1'
        {'controller':report.controller_check,'preflight':report.preflight,'report':report.report}[a.mode]()
