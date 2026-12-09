import glob, numpy as np
from main import load_and_split_docs

lens = [len(open(f, encoding="utf-8").read()) for f in glob.glob("docs/*.txt")]
print(len(lens), np.percentile(lens, [50, 90, 99]), max(lens))

for cs in (500, 1000, 1500, 2000, 2500, 3000):
    print(cs, len(load_and_split_docs(cs, cs // 5)))