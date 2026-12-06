<#
  Installs a portable Neo4j Community + Temurin JDK 21 under .\.neo4j (no admin, no Docker).
  Usage:  powershell -ExecutionPolicy Bypass -File scripts\setup_neo4j.ps1 [-Password <pwd>] [-Version 5.26.20]
  Then:   powershell -ExecutionPolicy Bypass -File scripts\start_neo4j.ps1
#>
param(
  [string]$Version = "5.26.20",
  [string]$Password = "graphrag-lemonade"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # makes Invoke-WebRequest much faster
$root = Join-Path (Split-Path $PSScriptRoot -Parent) ".neo4j"
New-Item -ItemType Directory -Force $root | Out-Null

# ---- JDK 21 ----
$jdkDir = Get-ChildItem $root -Directory -Filter "jdk-21*" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $jdkDir) {
  Write-Host "Downloading Temurin JDK 21..."
  $zip = Join-Path $root "jdk.zip"
  Invoke-WebRequest -UseBasicParsing "https://api.adoptium.net/v3/binary/latest/21/ga/windows/x64/jdk/hotspot/normal/eclipse" -OutFile $zip
  Expand-Archive $zip -DestinationPath $root -Force
  Remove-Item $zip
  $jdkDir = Get-ChildItem $root -Directory -Filter "jdk-21*" | Select-Object -First 1
}
Write-Host "JDK: $($jdkDir.FullName)"

# ---- Neo4j ----
$neoDir = Join-Path $root "neo4j-community-$Version"
if (-not (Test-Path $neoDir)) {
  Write-Host "Downloading Neo4j Community $Version..."
  $zip = Join-Path $root "neo4j.zip"
  Invoke-WebRequest -UseBasicParsing "https://dist.neo4j.org/neo4j-community-$Version-windows.zip" -OutFile $zip
  Expand-Archive $zip -DestinationPath $root -Force
  Remove-Item $zip
}
Write-Host "Neo4j: $neoDir"

$env:JAVA_HOME = $jdkDir.FullName
$env:Path = "$($jdkDir.FullName)\bin;$env:Path"
& "$neoDir\bin\neo4j-admin.bat" dbms set-initial-password $Password
Write-Host "Initial password set. Put NEO4J_PASSWORD=$Password in .env"
