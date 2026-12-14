---
title: "Margin-based Progress Measures for Grokking"
authors: "Jonas Ngnawé, Pascal Jr Tikeng Notsawo"
authorContributions:
  equal:
    - "Jonas Ngnawé"
    - "Pascal Jr Tikeng Notsawo"
venues:
  - "Workshop on Neural Network Artifacts as a New Data Modality, NeurIPS, 2026"
date: "2026-09-29"
paperUrl: "https://openreview.net/pdf?id=qvFYyLjhPZ"
tags: ["Grokking", "Generalization", "Margin", "Progress Measures"]
homepage: false
abstract: "Grokking is delayed generalization, where a neural network fits its training set long before generalizing to unseen data. We study instance margins as progress measures for this transition."
---

## Abstract

Grokking is delayed generalization, where a neural network fits its training set long before generalizing to unseen data. We study instance margins as progress measures for this transition. Across MLPs and LSTMs on modular arithmetic and a ResNet18 on shape classification, the label-free test logit margin and the decision-boundary margin remain low during memorization and rise with delayed generalization, while their rank agreement decreases. Beyond individual margins, memorization separates the train and test margin distributions, with stronger separation associated with longer grokking delays. These distributions progressively converge as models generalize, with convergence continuing even after near-perfect test accuracy is reached in the algorithmic models. These margin dynamics connect delayed generalization to distributional generalization beyond accuracy.
