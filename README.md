# omni-v05 image

Docker image with Python 3.12 and torch 2.7.1 (CUDA 12.8) plus six virtual environments
(`main`, `tabpfn`, `kumo`, `serie-a`, `serie-b`, `tabpfn35`) that share a single torch installation.

- `Dockerfile`: base image pinned by digest, system packages, shared base, one venv per family.
- `locks/`: fully pinned requirement lists with sha256 hashes (`LOCK_base.txt` is installed once; the others add only what is missing).
- `tests/`: smoke tests that run inside the image on randomly generated data (CPU only).
- `.github/workflows/build.yml`: frees disk space, builds, checks the size, runs the tests, and publishes to `ghcr.io/<owner>/omni-v05` only if everything passes. The digest is written in the job summary.

Layout inside the image: `/opt/v05/venvs/<name>/bin/python`, `/opt/v05/VENVS_ETAT.tsv`, `/opt/v05/info/` (freezes, package list, checks).
Model weights are NOT in the image.
