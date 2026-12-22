#!/usr/bin/env bash
# Template: upload a staged gene set (tools/gene_projection/stage_gene_files.py) to the genes
# Worker. Copy it, fill in the settings below (or pass them in the environment), read it, run it.
#
# The stage holds EVERY file the Worker serves, byte for byte, plus the new inferred files under
# new names (genes/c<NNNN>.b4). A Workers assets deploy replaces the whole asset set, so a served
# file that is missing from the stage stops being served; wrangler uploads only content it does
# not hold already. The live site keeps working after this step, because its manifest still names
# the files it named before. The site moves to the new files in a later site publish
# (deploy/combine_site.py with the stage's site_fragment), never by overwriting a served file:
# gene files are cached for a week and each is only valid with the scale of the manifest entry
# that names it.
#
# wrangler runs from its own empty working directory and the stage carries an .assetsignore, so
# wrangler's cache (account id and name) is never uploaded; the script checks afterwards that
# the path answers 404.
#
# Settings:
#   STAGE         the stage_genes directory (genes/, _headers, .assetsignore)
#   MANIFEST      the candidate site manifest (site_fragment/data/manifest.json)
#   NEW_MD5       stage_genes_new_files.md5 (the new files, as checked)
#   LIVE_MD5      md5 list of every file fetched from the Worker before this upload
#   PREV_VERSION  the Worker version that is live now (wrangler deployments status): the rollback
#   WRANGLER      the wrangler binary (default: npx --yes wrangler)
#   WORKDIR       an empty directory for wrangler to run in (default: a new temporary one)
#   WORKER, HOST  default bimp-st-genes and its workers.dev host
# Takes no arguments. Safe to re-run.
set -euo pipefail
[ $# -eq 0 ] || { echo "usage: publish_genes.sh   (no arguments; settings in the environment)"; exit 2; }
: "${STAGE:?set STAGE}" "${MANIFEST:?set MANIFEST}" "${NEW_MD5:?set NEW_MD5}" "${LIVE_MD5:?set LIVE_MD5}" "${PREV_VERSION:?set PREV_VERSION}"
WORKER="${WORKER:-bimp-st-genes}"
HOST="${HOST:-https://$WORKER.kocherlab.workers.dev}"
ORIGIN="${ORIGIN:-https://kocherlab.github.io}"
WRANGLER="${WRANGLER:-npx --yes wrangler}"
WORKDIR="${WORKDIR:-$(mktemp -d "${TMPDIR:-/tmp}/bimp-genes-wr.XXXXXX")}"
PYTHON="${PYTHON:-python3}"
mkdir -p "$WORKDIR"
wr() { ( cd "$WORKDIR" && CI=1 WRANGLER_SEND_METRICS=false $WRANGLER "$@" ); }

# ---- preflight: nothing is uploaded unless all of this holds
[ -d "$STAGE/genes" ] || { echo "missing $STAGE/genes (run stage_gene_files.py)"; exit 1; }
[ "$(cat "$STAGE/.assetsignore")" = "$(printf '.wrangler\n.assetsignore')" ] || { echo "bad $STAGE/.assetsignore"; exit 1; }
[ ! -e "$STAGE/.wrangler" ] || { echo "$STAGE/.wrangler exists: remove it"; exit 1; }
n=$(find "$STAGE/genes" -type f | wc -l)
[ "$n" -lt 20000 ] || { echo "$n files: over the 20,000-file limit of a free Worker"; exit 1; }
[ -z "$(find "$STAGE/genes" -type f -size 0 | head -1)" ] || { echo "the stage holds an empty file"; exit 1; }
[ -z "$(find "$STAGE/genes" -type f -size +25M | head -1)" ] || { echo "the stage holds a file over 25 MiB"; exit 1; }
( cd "$STAGE" && md5sum --quiet -c "$NEW_MD5" ) || { echo "new gene files differ from the checked export"; exit 1; }
( cd "$STAGE" && md5sum --quiet -c "$LIVE_MD5" ) || { echo "a currently served file differs in the stage"; exit 1; }
"$PYTHON" - "$STAGE" "$MANIFEST" "$n" "$NEW_MD5" "$LIVE_MD5" <<'EOF'
import json, os, re, sys
st, man, n, new_md5, live_md5 = sys.argv[1:]
m = json.load(open(man))
assert m.get("inferredMapping") == "canonical", m.get("inferredMapping")
g = m["genes"]
bad = [x["file"] for x in g if not (os.path.isfile(os.path.join(st, x["file"])) and os.path.getsize(os.path.join(st, x["file"])))]
assert not bad, f"{len(bad)} manifest gene files missing or empty in the stage, e.g. {bad[:3]}"
inferred = [x for x in g if x["kind"] == "inferred"]
assert inferred and all(re.fullmatch(r"genes/c\d{4}\.b4", x["file"]) for x in inferred)
listed = {l.split()[1] for f in (new_md5, live_md5) for l in open(f) if l.strip()}
assert len(listed) == int(n), f"the two md5 lists name {len(listed)} files, the stage holds {n}"
print(f"manifest: {len(g)} genes ({len(inferred)} inferred), every file in the stage; stage: {n} files, all in an md5 list")
EOF
wr whoami 2>&1 | grep -i -E "logged in" || { echo "wrangler is not logged in"; exit 1; }
echo "deployed now (expect $PREV_VERSION at 100%):"
wr deployments status --name "$WORKER" 2>&1 | grep -v -i -E "account|token" || true

# ---- upload
echo "== deploying $WORKER ($n gene files)"
wr deploy --name "$WORKER" --assets "$STAGE" --compatibility-date 2026-10-19 | grep -v -E "^\+ /"
[ ! -e "$STAGE/.wrangler" ] || echo "note: wrangler wrote $STAGE/.wrangler (ignored by .assetsignore)"
sleep 5

# ---- checks: a sample of old and new files answers 200 with CORS and the staged bytes; the
#      account cache file and .assetsignore answer 404
bad=0
sample=$( { head -2 "$LIVE_MD5"; tail -2 "$LIVE_MD5"; head -3 "$NEW_MD5"; tail -3 "$NEW_MD5"; } | awk '{print $2}')
for p in $sample; do
  c=$(curl -q -s -o /dev/null -w "%{http_code}" "$HOST/$p")
  o=$(curl -q -s -o /dev/null -D - -H "Origin: $ORIGIN" "$HOST/$p" | grep -i -c "^access-control-allow-origin" || true)
  [ "$c" = "200" ] && [ "$o" -ge 1 ] || { bad=1; echo "FAIL $p: status $c, CORS header lines $o"; }
  a=$(curl -q -s "$HOST/$p" | md5sum | cut -d' ' -f1); b=$(md5sum < "$STAGE/$p" | cut -d' ' -f1)
  [ "$a" = "$b" ] || { bad=1; echo "FAIL $p: served md5 $a != staged $b"; }
done
for p in .wrangler/cache/wrangler-account.json .assetsignore; do
  c=$(curl -q -s -o /dev/null -w "%{http_code}" "$HOST/$p")
  [ "$c" = "404" ] || { bad=1; echo "FAIL /$p answers $c (expected 404)"; }
done
if [ "$bad" = "0" ]; then
  echo "ALL CHECKS PASSED. The live site is unchanged (it still reads the files its manifest names)."
  echo "Next: publish a site whose manifest names the new files (deploy/combine_site.py --genes $MANIFEST)."
else
  echo "CHECKS FAILED: do not publish the site. Roll back with:"
  echo "  (cd $WORKDIR && $WRANGLER rollback $PREV_VERSION --name $WORKER)"
  exit 1
fi
