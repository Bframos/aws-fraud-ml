"""Métricas de viés nos dados (pre-training), com as mesmas fórmulas do SageMaker Clarify, sem o serviço.

O Clarify fechou a novos clientes (julho de 2026); a AWS recomenda calcular as métricas e o SHAP diretamente.
Convenção do Clarify: o grupo `d` é o facet em análise (o possivelmente desfavorecido) e `a` é o resto.
  CI  (class imbalance)             = (n_a - n_d) / (n_a + n_d)        -1..1, 0 = grupos do mesmo tamanho
  DPL (diff. in proportions labels) = q_a - q_d                        q = proporção de etiquetas positivas (fraude)
  DI  (disparate impact)            = q_d / q_a                        1 = igual; <0.8 ou >1.25 costuma sinalizar
  KL / JS                           divergência entre as distribuições de etiquetas de a e d
"""
import numpy as np
import pandas as pd


def _kl(p, q):
    p, q = np.clip(np.asarray(p, float), 1e-12, None), np.clip(np.asarray(q, float), 1e-12, None)
    return float(np.sum(p * np.log(p / q)))


def pre_training_bias(df, label, in_d):
    """`in_d`: máscara booleana (True = grupo d). Devolve um dicionário com as métricas."""
    d, a = df[in_d], df[~in_d]
    n_d, n_a = len(d), len(a)
    q_d, q_a = float(d[label].mean()), float(a[label].mean())
    pd_ = np.array([1 - q_d, q_d])
    pa_ = np.array([1 - q_a, q_a])
    m = (pd_ + pa_) / 2
    return {"n_d": n_d, "n_a": n_a, "fraud_rate_d": q_d, "fraud_rate_a": q_a,
            "CI": (n_a - n_d) / (n_a + n_d), "DPL": q_a - q_d,
            "DI": q_d / q_a if q_a else float("nan"),
            "KL": _kl(pa_, pd_), "JS": 0.5 * _kl(pa_, m) + 0.5 * _kl(pd_, m)}
