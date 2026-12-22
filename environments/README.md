# Environments

Most steps run in the main environment. contrastiveVI+ and the three foundation models need their
own, because they pin other versions of scvi-tools or torch. Each file says how to install it.

| file | kind | for |
|---|---|---|
| [`main.yml`](main.yml) | conda (Python 3.10) and pip | everything else: data preparation, labels, gpAE and the other models, scoring and the analyses |
| [`contrastivevi_plus.txt`](contrastivevi_plus.txt) | pip | contrastiveVI+ |
| [`uce.txt`](uce.txt) | pip | UCE |
| [`transcriptformer.txt`](transcriptformer.txt) | pip (Python 3.11) | TranscriptFormer |
| [`state.txt`](state.txt) | pip | STATE |
| [`trade_r.yml`](trade_r.yml) | conda (R 4.4) | TRADE in the held-out pilot screens (`analyses/heldout_pilot/run_trade.R`) |

The files for UCE, TranscriptFormer and STATE list the versions the runs recorded, not a full
package list.
