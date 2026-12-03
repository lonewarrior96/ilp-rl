#!/bin/sh
# Assemble the arXiv source bundle in paper/arxiv/ and paper/ilp-rl-arxiv.tar.gz.
# Usage: sh paper/make_arxiv.sh   (from anywhere; needs tectonic)
# The bundle is self-contained: main.tex, main.bbl, refs.bib, tables/, figs/.
set -eu
cd "$(dirname "$0")"
tectonic --keep-intermediates main.tex
rm -rf arxiv
mkdir -p arxiv/tables arxiv/figs
cp main.tex main.bbl refs.bib arxiv/
cp tables/*.tex arxiv/tables/
# only the figures main.tex includes
for f in $(grep -o 'figs/[A-Za-z0-9_.-]*\.png' main.tex | sort -u); do
  cp "$f" arxiv/figs/
done
# refuse to ship an anonymised or machine-specific source
grep -q '^\\anonymousfalse' arxiv/main.tex
if grep -n '/Users/' arxiv/main.tex arxiv/tables/*.tex; then
  echo "absolute path found in bundle" >&2; exit 1
fi
# check the bundle builds on its own, then drop build products
(cd arxiv && tectonic --keep-intermediates main.tex >/dev/null 2>&1 \
  && rm -f main.aux main.log main.blg main.pdf)
tar -czf ilp-rl-arxiv.tar.gz -C arxiv .
echo "bundle: $(pwd)/arxiv  archive: $(pwd)/ilp-rl-arxiv.tar.gz"
