from figkit import *


@fig("fa_choose_algo")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.22; ranksep=0.3;
    node [fontsize=12];
    s [label="What kind of data / task?" fillcolor="#1D3557" fontcolor="white"];
    t [label="tabular" shape=diamond style=filled fillcolor="#FFF1CC"]; u [label="images" fillcolor="#DCEEFB"]; x [label="text" fillcolor="#FFE3E3"]; q [label="sequences /\\ntime series" fillcolor="#D7F5F2"];
    l [label="labels?" shape=diamond style=filled fillcolor="#FFF1CC"];
    sup [label="baseline: linear / logistic regression\\nthen: random forest → gradient boosting\\n(XGBoost / LightGBM / CatBoost)" fillcolor="#E8E3FF"];
    uns [label="K-means / GMM / DBSCAN,\\nPCA / UMAP, Isolation Forest" fillcolor="#E8E3FF"];
    ui [label="pretrained CNN / ViT +\\ntransfer learning" fillcolor="#DCEEFB"];
    xt [label="embeddings + classifier, SetFit,\\nfine-tuned BERT, or prompted LLM / RAG" fillcolor="#FFE3E3"];
    qt [label="seasonal-naive / ARIMA baseline,\\ngradient boosting on lag features,\\nLSTM / 1-D CNN / transformer" fillcolor="#D7F5F2"];
    s->{t u x q}; t->l; l->sup [label="yes"]; l->uns [label="no"]; u->ui; x->xt; q->qt; }'''


@fig("fa_choose_metric")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.18; ranksep=0.35;
    node [fontsize=12];
    a [label="task" fillcolor="#1D3557" fontcolor="white"];
    r [label="regression" fillcolor="#DCEEFB"]; c [label="classification" fillcolor="#FFE3E3"]; k [label="ranking /\\nretrieval" fillcolor="#D7F5F2"]; g [label="generation" fillcolor="#E8E3FF"];
    r1 [label="RMSE (big errors matter)\\nMAE (robust)\\nMAPE (relative)\\nR² (variance explained)" shape=note fillcolor="white"];
    c1 [label="balanced: accuracy, F1\\nimbalanced: PR-AUC, F1/Fβ, recall@precision\\nranking quality: ROC-AUC\\nprobabilities: log loss, Brier, calibration" shape=note fillcolor="white"];
    k1 [label="precision@k, recall@k,\\nMRR, MAP, nDCG" shape=note fillcolor="white"];
    g1 [label="perplexity, BLEU / ROUGE,\\nbenchmarks, LLM-as-judge,\\nhuman preference" shape=note fillcolor="white"];
    a->{r c k g}; r->r1; c->c1; k->k1; g->g1; }'''
