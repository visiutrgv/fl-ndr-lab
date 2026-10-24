#!/usr/bin/env bash
# Creates a lab CA, TLS certificates for storage.lab and web.lab, the WebDAV
# htpasswd file, and secrets.env with the client side passwords.
#
# Run once per lab build, from lab/pilot/. Output goes to ./certs (gitignored)
# and ./secrets.env (gitignored). Rerunning refuses to overwrite unless --force.
set -euo pipefail
cd "$(dirname "$0")"

if [[ -d certs && "${1:-}" != "--force" ]]; then
  echo "certs/ already exists. Use --force to replace it." >&2
  exit 1
fi
rm -rf certs && mkdir -p certs

# 1. Lab CA. The client trusts this with --ca-cert, so TLS validates normally.
openssl req -x509 -newkey rsa:3072 -nodes -days 365 \
  -subj "/CN=FLNDR Lab CA" \
  -keyout certs/ca.key -out certs/ca.crt 2>/dev/null

# 2. One certificate per service, signed by the CA. SAN covers name and fixed IP.
issue() {
  local name=$1 ip=$2
  openssl req -newkey rsa:2048 -nodes -subj "/CN=${name}.lab" \
    -keyout "certs/${name}.key" -out "certs/${name}.csr" 2>/dev/null
  openssl x509 -req -in "certs/${name}.csr" -CA certs/ca.crt -CAkey certs/ca.key \
    -CAcreateserial -days 365 -out "certs/${name}.crt" \
    -extfile <(printf "subjectAltName=DNS:%s.lab,IP:%s\nextendedKeyUsage=serverAuth" "$name" "$ip") \
    2>/dev/null
  rm -f "certs/${name}.csr"
}
issue storage 172.30.0.10
issue web 172.30.0.11

# 3. Two storage accounts on the same server:
#    backup: the legitimate backup and sync workflows
#    drop:   the attacker controlled account used by exfiltration sessions
# Same server software and same client software for both labels on purpose.
pw_backup=$(openssl rand -hex 16)
pw_drop=$(openssl rand -hex 16)
{
  printf "backup:%s\n" "$(openssl passwd -apr1 "$pw_backup")"
  printf "drop:%s\n" "$(openssl passwd -apr1 "$pw_drop")"
} > certs/htpasswd

cat > secrets.env <<EOF
FLNDR_PASS_BACKUP=${pw_backup}
FLNDR_PASS_DROP=${pw_drop}
EOF
chmod 600 secrets.env certs/*.key

# The CA private key is not needed after issuing. Keep it out of the lab VM's
# working copy so a compromised lab container can't mint certificates.
mv certs/ca.key "certs/ca.key.REMOVE-ME"
echo "Done. Move certs/ca.key.REMOVE-ME to your secret store, then delete it here."
