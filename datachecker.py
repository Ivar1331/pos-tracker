from io import open
from conllu import parse_incr

data_file = open("mr_ufal-ud-train.conllu", "r", encoding="utf-8")
for tokenlist in parse_incr(data_file):
    print(tokenlist)