#!/bin/bash
# Rebuild the documentation after changing tutorial.ipynb or any page:
# split the tutorial into the notebooks/ pages, then build the book from scratch.
# 'jb build' alone only adds files, so figures of earlier builds would stay in _build;
# 'jb clean' first removes them (everything in _build is generated, notebooks are not run).
set -e
cd "$(dirname "$0")"
python split_notebook.py
jb clean .
jb build .
