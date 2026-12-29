"""TorchSpec replay tools. See dct and segment for the wire contracts.

Prepare public records with dedup.deduplicate before capturing the window of
hidden states for each retained trace. Run python -m tools.spec_train.train
--help for offline replay. Capture spools are private even during inspection.
"""
