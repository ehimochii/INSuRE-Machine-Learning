PYTHON := python

.PHONY: all rules scorefusion frameworks abolition walkforward combined autoencoder isoforest figures clean

# Everything described in the paper, run back to back: the standalone model
# tests, then the rules-only/ML-only/combined comparison, then the
# ablation, then walk-forward validation, which also produce figures.
all: autoencoder isoforest rules scorefusion frameworks abolition walkforward

# Walk-forward (sliding window) validation: train on 1000 rows, test on the
# next 1000, slide forward, repeat across the whole timeline - checks for
# drift over time instead of relying on one static 80/20 split.
walkforward:
	$(PYTHON) expirements/expirement_walkforward.py

# Rule-based detector only (NSA/CISA guide rules) on the real
# data/Normal vs data/Attacks k8s data.
rules:
	$(PYTHON) models/rulechecker.py

# Experiments with different score-fusion strategies (average/max/weighted)
# for combining the autoencoder + Isolation Forest, on the real k8s data.
scorefusion:
	$(PYTHON) expirements/expirement_scorefusion.py

# The full comparison: rules only, ML only, and combined (KABD), all on
# the same real k8s data, plus an ROC figure for the ML score.
frameworks:
	$(PYTHON) expirements/expirement_frameworks.py

# Ablation: runs the ML detector with and without process_creation_rate,
# since that one feature almost perfectly separates normal from attack on
# its own - this checks whether detection actually needs the other features.
abolition:
	$(PYTHON) expirements/expirement_abolition.py

# Just the combined detector (rules first, ML only votes on what rules miss)
combined:
	$(PYTHON) models/KABD.py

# Autoencoder by itself, on the real k8s data
autoencoder:
	$(PYTHON) models/autoencoder.py

# Isolation Forest by itself, on the real k8s data
isoforest:
	$(PYTHON) models/isolationforest.py

# Alias for whichever target(s) currently produce saved figures
figures: frameworks

# Remove Python bytecode caches
clean:
	rm -rf __pycache__ models/__pycache__ data/__pycache__ expirements/__pycache__
