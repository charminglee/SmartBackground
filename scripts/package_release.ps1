# 构建 SmartBackground 绿色发布包至 release/，模型直接与 smart-background.exe 并排存放。
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$releaseDir = Join-Path $repoRoot 'release'

Push-Location $repoRoot
try {
    cargo build --release
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build --release 失败，退出码：$LASTEXITCODE"
    }

    New-Item -ItemType Directory -Force -Path $releaseDir | Out-Null
    Copy-Item -Force (Join-Path $repoRoot 'build\release\smart-background.exe') (Join-Path $releaseDir 'smart-background.exe')

    # 若构建目录生成了运行时 DLL（如 DirectML），一并拷贝到 exe 旁边。
    Get-ChildItem (Join-Path $repoRoot 'build\release') -File -Filter '*.dll' -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item -Force $_.FullName (Join-Path $releaseDir $_.Name)
    }

    Write-Output "已输出绿色发布目录：$releaseDir"
    Get-ChildItem $releaseDir | Select-Object Name, Length
}
finally {
    Pop-Location
}
