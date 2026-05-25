# Gateway Configuration

The gateway translates **combo names** (model aliases used in application
config) into concrete provider + model pairs. This document covers how to
configure combos and providers.

## Providers

A *provider* is an upstream OpenAI-compatible endpoint. Add entries under the
`providers` key:

```yaml
providers:
  9router:
    base_url: http://localhost:20128   # local 9router proxy
    api_key: ""                        # 9router uses a sidecar token
  pioner:
    base_url: https://api.pioner.ai/v1
    api_key: sk-pioner-...
  almeire:
    base_url: https://api.almeire.com/v1
    api_key: sk-almeire-...
```

### Supported providers

| Name       | Base URL                          | Notes                          |
|------------|-----------------------------------|--------------------------------|
| 9router    | http://localhost:20128            | Local proxy, no auth needed    |
| PIONER     | https://api.pioner.ai/v1          | Requires API key               |
| almeire    | https://api.almeire.com/v1        | Requires API key               |

## Combos

A *combo* maps a friendly name to a provider + model pair. The gateway looks
up the combo at request time and routes to the correct provider.

```yaml
combos:
  kiro:
    provider: 9router
    model: almeire/mimo-v2.5-pro
    temperature: 0.2

  coding:
    provider: 9router
    model: kr/claude-opus-4.7
    temperature: 0.0

  reasoning:
    provider: pioner
    model: reasoning-v1
    temperature: 0.1

  quick:
    provider: almeire
    model: almeire/mimo-v2.5
    temperature: 0.3
```

### Combo reference

| Combo      | Provider   | Model                  | Temp  | Use case                     |
|------------|------------|------------------------|-------|------------------------------|
| kiro       | 9router    | almeire/mimo-v2.5-pro  | 0.2   | Default agent combo          |
| coding     | 9router    | kr/claude-opus-4.7     | 0.0   | High-quality code generation |
| reasoning  | pioner     | reasoning-v1           | 0.1   | Multi-step reasoning tasks   |
| quick      | almeire    | almeire/mimo-v2.5      | 0.3   | Fast, lightweight queries    |

## Environment Variables

Sensitive values can be referenced via environment variables instead of
hard-coding them in the YAML file:

```yaml
providers:
  pioner:
    base_url: https://api.pioner.ai/v1
    api_key: ${PIONER_API_KEY}
  almeire:
    base_url: https://api.almeire.com/v1
    api_key: ${ALMEIRE_API_KEY}
```

The gateway expands `${VAR}` patterns at startup.

## Full Example

```yaml
providers:
  9router:
    base_url: http://localhost:20128
    api_key: ""
  pioner:
    base_url: https://api.pioner.ai/v1
    api_key: ${PIONER_API_KEY}
  almeire:
    base_url: https://api.almeire.com/v1
    api_key: ${ALMEIRE_API_KEY}

combos:
  kiro:
    provider: 9router
    model: almeire/mimo-v2.5-pro
    temperature: 0.2
  coding:
    provider: 9router
    model: kr/claude-opus-4.7
    temperature: 0.0
  reasoning:
    provider: pioner
    model: reasoning-v1
    temperature: 0.1
  quick:
    provider: almeire
    model: almeire/mimo-v2.5
    temperature: 0.3
```

Save this as `gateway.yaml` (or any name) and point the CLI or library at it:

```bash
mimo-agent-platform gateway --config gateway.yaml
```
