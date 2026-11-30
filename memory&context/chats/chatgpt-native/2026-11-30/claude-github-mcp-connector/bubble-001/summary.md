# Claude GitHub MCP connector setup

- Date: 2026-11-30
- Status: VERIFIED for endpoint and GitHub repository access; Claude connector authentication remains pending user action.
- Target: `orionrayy/ai-determinism-engine`
- Official MCP endpoint: `https://api.githubcopilot.com/mcp/`
- Official server: https://github.com/github/github-mcp-server
- Recommended authentication: a fine-grained PAT limited to the target repository, stored only in Claude's connector request headers as `Authorization: Bearer <TOKEN>`.
- Safety: never paste the token into ChatGPT or commit it to a repository.
- Remaining step: the user must create the token and complete the Claude custom connector UI flow. Do not represent the connector as installed before Claude confirms it.
