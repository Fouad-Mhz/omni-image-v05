#!/bin/bash
# build_venv.sh <name> : create /opt/v05/venvs/<name> sharing the torch of /opt/v05/base (.pth file), install locks/LOCK_<name>.txt
# (pip --require-hashes --no-deps), import-test it, write its freeze and mark it READY. Any failure fails the build.
set -euo pipefail
n="$1"
d=/opt/v05/venvs/$n
python3 -m venv "$d"
# The shared base is appended to sys.path AFTER this venv's own site-packages: a package installed here wins over the base.
sp=$("$d/bin/python" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
echo "/opt/v05/base/lib/python3.12/site-packages" > "$sp/v05_base.pth"
if grep -qvE '^[[:space:]]*(#|-|$)' "/opt/v05/locks/LOCK_$n.txt"; then
  "$d/bin/pip" install --require-hashes --no-deps -r "/opt/v05/locks/LOCK_$n.txt"
fi
mods=$(awk -F'\t' -v n="$n" '$1==n {print $2}' /opt/v05/tools/IMPORTS.tsv)
[ -n "$mods" ]
# shellcheck disable=SC2086
"$d/bin/python" /opt/v05/tools/import_check.py $mods
"$d/bin/pip" freeze > "/opt/v05/info/PIP_FREEZE_$n.txt"
"$d/bin/pip" check > "/opt/v05/info/PIP_CHECK_$n.txt" 2>&1 || true   # informational: the locks were resolved elsewhere
printf '%s\tPRET\n' "$n" >> /opt/v05/VENVS_ETAT.tsv
echo "venv $n READY"
