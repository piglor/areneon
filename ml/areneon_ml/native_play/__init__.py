"""Batched GPU inference of the native training loop (ADR-032 step L1, #1537).

Bucketed fixed-shape forward passes of the Battle and Preview networks, captured as CUDA graphs
on one dedicated stream, with the tempered masked softmax of ``NetworkScorer`` on the device. It
runs from the unshipped ``ml/gpu-env`` environment (CUDA torch); every piece except the CUDA graph
capture also runs on the CPU, which is what CI exercises (the CPU twin).
"""
