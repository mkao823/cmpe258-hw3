"""nanolm.benchmarks run, plus --log_samples (per-question records for paired tests). Library code untouched."""
import sys
from nanolm import benchmarks as B
orig = B.jobs_for
def jobs_for(cfg):
    js = orig(cfg)
    for j in js:
        j["cmd"].insert(j["cmd"].index("--tasks"), "--log_samples")
    return js
B.jobs_for = jobs_for
sys.stdout.reconfigure(line_buffering=True)
B.run(sys.argv[1], int(sys.argv[2]), False)
