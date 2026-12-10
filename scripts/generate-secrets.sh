#!/bin/bash
# ==============================================================================
# KRYSTAL STACK - SECRET GENERATION SCRIPT
# ==============================================================================
# Generates cryptographically secure secrets for production deployment
# Run once during initial setup, then store securely (Vault, 1Password, etc.)
# ==============================================================================

set -euo pipefail

SECRETS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../secrets" && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() { echo -e "${GREEN}[INFO]${NC} $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }

# Check if secrets already exist
if [[ -f "${SECRETS_DIR}/postgres_password.txt" ]]; then
    log_warn "Secrets already exist in ${SECRETS_DIR}"
    read -p "Overwrite? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        log_info "Aborted."
        exit 0
    fi
fi

mkdir -p "${SECRETS_DIR}"
chmod 700 "${SECRETS_DIR}"

log_info "Generating secrets in ${SECRETS_DIR}..."

# 1. Traefik ACME Email (not a secret, but required)
cat > "${SECRETS_DIR}/traefik_acme_email.txt" <<EOF
admin@krystal.mesh
EOF
log_info "Generated: traefik_acme_email.txt"

# 2. PostgreSQL Password (32 chars, base64)
openssl rand -base64 32 | tr -d '\n' > "${SECRETS_DIR}/postgres_password.txt"
log_info "Generated: postgres_password.txt"

# 3. Redis Password (32 chars, base64)
openssl rand -base64 32 | tr -d '\n' > "${SECRETS_DIR}/redis_password.txt"
log_info "Generated: redis_password.txt"

# 4. JWT Secret (64 chars, base64 - for RS256 use key pair instead)
openssl rand -base64 64 | tr -d '\n' > "${SECRETS_DIR}/jwt_secret.txt"
log_info "Generated: jwt_secret.txt"

# 5. Grafana Admin Password (24 chars)
openssl rand -base64 24 | tr -d '\n' > "${SECRETS_DIR}/grafana_password.txt"
log_info "Generated: grafana_password.txt"

# 6. OpenAI API Key (placeholder - user must fill in)
cat > "${SECRETS_DIR}/openai_api_key.txt" <<EOF
sk-your-openai-api-key-here
EOF
log_warn "Generated: openai_api_key.txt (PLACEHOLDER - REPLACE WITH REAL KEY)"

# 7. Generate mTLS CA Certificate for service-to-service auth
log_info "Generating mTLS CA certificate..."
openssl req -x509 -newkey rsa:4096 -sha256 \
    -keyout "${SECRETS_DIR}/ca.key" \
    -out "${SECRETS_DIR}/ca.crt" \
    -days 3650 \
    -nodes \
    -subj "/CN=Krystal Stack CA/O=KrystalStack/C=SK" \
    2>/dev/null

# Generate service certificate signed by CA
openssl req -newkey rsa:4096 -sha256 \
    -keyout "${SECRETS_DIR}/service.key" \
    -out "${SECRETS_DIR}/service.csr" \
    -nodes \
    -subj "/CN=krystal-service/O=KrystalStack/C=SK" \
    2>/dev/null

openssl x509 -req -in "${SECRETS_DIR}/service.csr" \
    -CA "${SECRETS_DIR}/ca.crt" \
    -CAkey "${SECRETS_DIR}/ca.key" \
    -CAcreateserial \
    -out "${SECRETS_DIR}/service.crt" \
    -days 365 \
    -sha256 \
    -extfile <(echo -e "subjectAltName=DNS:krystal-service,DNS:*.krystal-internal,DNS:localhost\nkeyUsage=digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth,clientAuth") \
    2>/dev/null

chmod 600 "${SECRETS_DIR}"/*.key
chmod 644 "${SECRETS_DIR}"/*.crt "${SECRETS_DIR}"/*.txt

log_info "Generated mTLS certificates:"
log_info "  - ca.crt (CA certificate - distribute to all services)"
log_info "  - ca.key (CA private key - KEEP SECURE)"
log_info "  - service.crt (Service certificate)"
log_info "  - service.key (Service private key)"

# Clean up CSR and serial
rm -f "${SECRETS_DIR}/service.csr" "${SECRETS_DIR}/ca.srl"

# 8. Create .env file for docker-compose
cat > "${SCRIPT_DIR}/../.env.production" <<EOF
# Krystal Stack Production Environment
# Generated: $(date -u +"%Y-%m-%dT%H:%M:%SZ")
# DO NOT COMMIT TO GIT

DOMAIN=krystal.mesh
TRAEFIK_DASHBOARD_AUTH=admin:\$\$apr1\$\$...  # Generate with: htpasswd -nb admin password

# Database
POSTGRES_PASSWORD=$(cat "${SECRETS_DIR}/postgres_password.txt")

# Redis
REDIS_PASSWORD=$(cat "${SECRETS_DIR}/redis_password.txt")

# JWT
JWT_SECRET=$(cat "${SECRETS_DIR}/jwt_secret.txt")

# Grafana
GRAFANA_PASSWORD=$(cat "${SECRETS_DIR}/grafana_password.txt")
EOF

chmod 600 "${SCRIPT_DIR}/../.env.production"
log_info "Generated: .env.production (chmod 600)"

# 9. Display summary
echo
log_info "=== SECRET GENERATION COMPLETE ==="
echo
echo "Secrets directory: ${SECRETS_DIR}"
echo
echo "Next steps:"
echo "  1. Edit ${SECRETS_DIR}/openai_api_key.txt with your actual OpenAI key"
echo "  2. Generate Traefik dashboard auth: htpasswd -nb admin 'your-password'"
echo "  3. Update .env.production with the generated auth string"
echo "  4. Store all secrets in your password manager / Vault"
echo "  5. Deploy with: docker-compose -f docker-compose.production.yml --env-file .env.production up -d"
echo
log_warn "IMPORTANT: Never commit secrets/ or .env.production to git!"
echo "Add to .gitignore:"
echo "  secrets/"
echo "  .env.production"
echo "  *.key"
echo "  *.crt"