# Krystal Stack - Secrets Management

## Directory Structure
```
secrets/
├── traefik_acme_email.txt      # Email for Let's Encrypt ACME registration
├── postgres_password.txt       # PostgreSQL password (32+ chars)
├── redis_password.txt          # Redis password (32+ chars)
├── jwt_secret.txt              # JWT signing secret (64+ chars, base64)
├── openai_api_key.txt          # OpenAI API key
├── grafana_password.txt        # Grafana admin password
└── ca.crt                      # CA certificate for mTLS (generated)
```

## Generation Script
Run `./scripts/generate-secrets.sh` to create all secrets with secure random values.

## Docker Swarm / Kubernetes
For production, use:
- **Docker Swarm**: `docker secret create ...`
- **Kubernetes**: `kubectl create secret generic ...`
- **HashiCorp Vault**: Dynamic secrets

## Security Requirements
- All secrets must be 32+ characters (passwords) or 64+ (JWT)
- Use `openssl rand -base64 48` for generation
- Rotate every 90 days
- Never commit to git