# Starts the portable Neo4j installed by setup_neo4j.ps1 in the foreground (Ctrl+C to stop).
$ErrorActionPreference = "Stop"
$root = Join-Path (Split-Path $PSScriptRoot -Parent) ".neo4j"
$jdkDir = Get-ChildItem $root -Directory -Filter "jdk-21*" | Select-Object -First 1
$neoDir = Get-ChildItem $root -Directory -Filter "neo4j-community-*" | Sort-Object Name -Descending | Select-Object -First 1
if (-not $jdkDir -or -not $neoDir) { throw "Run scripts\setup_neo4j.ps1 first." }
$env:JAVA_HOME = $jdkDir.FullName
$env:Path = "$($jdkDir.FullName)\bin;$env:Path"
Write-Host "Starting $($neoDir.Name)  ->  browser http://localhost:7474  bolt://localhost:7687"
& "$($neoDir.FullName)\bin\neo4j.bat" console
