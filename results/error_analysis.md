## Detection by laundering pattern (test split, mean over 3 seeds)

| pattern               |   test laundering tx |   attempts |   XGBoost tx recall (%) |   GNN tx recall (%) |   XGBoost attempts detected (%) |   GNN attempts detected (%) |
|:----------------------|---------------------:|-----------:|------------------------:|--------------------:|--------------------------------:|----------------------------:|
| (not in pattern file) |                  459 |            |                     0.5 |                 2.8 |                           nan   |                       nan   |
| GATHER-SCATTER        |                  401 |         39 |                    74.6 |                81   |                            92.3 |                        97.4 |
| SCATTER-GATHER        |                  252 |         23 |                    70.2 |                66.7 |                            76.8 |                        92.8 |
| FAN-OUT               |                  140 |         21 |                    71.9 |                77.4 |                            88.9 |                        90.5 |
| STACK                 |                  140 |         26 |                    54.3 |                43.3 |                            71.8 |                        78.2 |
| FAN-IN                |                  137 |         20 |                    67.6 |                59.4 |                            85   |                        90   |
| CYCLE                 |                  109 |         25 |                    52   |                46.8 |                            76   |                        69.3 |
| RANDOM                |                   86 |         17 |                    67.8 |                55   |                            86.3 |                        90.2 |
| BIPARTITE             |                   74 |         21 |                    46.8 |                41.9 |                            55.6 |                        92.1 |


## Model agreement on test laundering transactions

| group          |   laundering tx |
|:---------------|----------------:|
| caught by both |             699 |
| only XGBoost   |             206 |
| only GNN       |             202 |
| missed by both |             691 |


## False positives by payment format

| payment_format   |   XGBoost false positives |   GNN false positives |
|:-----------------|--------------------------:|----------------------:|
| ACH              |                       270 |                   283 |