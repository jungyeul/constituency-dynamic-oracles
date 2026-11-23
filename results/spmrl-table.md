SPMRL test F1 with seed 1111, the largest available training splits, and supplied sentence/token boundaries. Current canonical runs use ten full-data passes, pretrained BERT, and character LMs where available. The prior BU parser shifts predicted POS preterminals and learns its lexical representations locally. Dashes indicate pending runs or scores. JP-EVALB uses multiset bracket matching. Hebrew and Swedish reuse their largest available splits.

| Language | Train trees | TD EVALB | TD JP-EVALB | BU EVALB | BU JP-EVALB | Prior BU EVALB | Prior BU JP-EVALB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Basque | 7,577 | --- | --- | --- | --- | 78.96 | 78.96 |
| French | 14,759 | --- | --- | --- | --- | 80.44 | 80.44 |
| German | 40,472 | --- | --- | --- | --- | 79.27 | 79.27 |
| Hebrew | 5,000 | --- | --- | --- | --- | 88.14 | 88.14 |
| Hungarian | 8,143 | --- | --- | --- | --- | 86.91 | 86.91 |
| Korean | 23,010 | --- | --- | --- | --- | 82.04 | 82.04 |
| Polish | 6,578 | --- | --- | --- | --- | 91.64 | 91.64 |
| Swedish | 4,999 | --- | --- | --- | --- | 78.59 | 78.59 |
