# Docs

Read in this order if the project is new to you.

1. [Glossary](00-glossary.md): the algebra, sensing, and metric terms on one page.
2. [Clifford network vs a usual network](clifford-vs-usual.md): what a geometric-product layer changes and what it keeps.
3. [Whitepaper](clifford-magnetometer-whitepaper.md): the magnetometer study in full, with every number the top-level README quotes.
4. [arXiv draft](arxiv/main.pdf): the same study as a six-page paper. The [LaTeX source](arxiv/README.md) builds it. Not submitted.
5. [Design notes](design/): the plan each stream was built from. The magnetometer note puts each experiment's expected shape next to what was observed. The n-body note lists the milestones.

The [figures](figures/) are generated, not drawn. `plot_mag_results` redraws them from the sweep CSVs, and `scripts/reproduce.sh` reruns everything that feeds them.

The software citation is [`CITATION.cff`](../CITATION.cff) at the repo root.
