# Preprocessing

This directory is reserved for reusable preprocessing modules. Most currently implemented source-specific preprocessing lives in `scripts/data/` because those programs also manage file paths and exports.

Do not duplicate working transformations here. New reusable functions may be placed here when they are imported by multiple scripts, accompanied by tests and clear input/output contracts. Learned transformations such as imputation, scaling, encoding, or feature selection must be fitted inside training folds to prevent leakage.
