# Configure OpenClaw to (1) use Lemonade as its local LLM provider and (2) load the helios-kb skill.
# Requires: Node 24.16+ and `npm install -g openclaw@latest`, Lemonade Server running on :13305.
param(
    [string]$LemonadeUrl = "http://localhost:13305/api/v1",
    [string]$Model = "Qwen3-4B-GGUF"
)
$ErrorActionPreference = "Stop"
$Project   = Split-Path -Parent $PSScriptRoot
$Workspace = Join-Path $PSScriptRoot "workspace"
$SkillDir  = Join-Path $Workspace "skills\helios-kb"
New-Item -ItemType Directory -Force $SkillDir | Out-Null

# Skill: substitute the absolute project path into the template
(Get-Content (Join-Path $PSScriptRoot "SKILL.template.md") -Raw -Encoding UTF8).Replace("__PROJECT__", $Project) |
    Set-Content (Join-Path $SkillDir "SKILL.md") -Encoding UTF8

# OpenClaw onboarding, non-interactive, pointing at Lemonade (OpenAI-compatible, no auth)
openclaw.cmd onboard --non-interactive --accept-risk --skip-health --skip-channels --skip-daemon `
    --skip-search --skip-ui --skip-hooks `
    --auth-choice custom-api-key --custom-base-url $LemonadeUrl --custom-model-id $Model `
    --custom-provider-id lemonade --custom-compatibility openai --custom-no-auth --custom-text-input `
    --workspace $Workspace

openclaw.cmd skills list | Select-String "helios"
Write-Host "Done. Try:  openclaw agent --agent main --local --message `"Who fixed incident HX-17?`""
