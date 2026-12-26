[CmdletBinding()]
param(
    [string]$Python = "",
    [string]$TorchIndexUrl = "",
    [switch]$Isolated,
    [switch]$Dev,
    [switch]$TestOnly
)

# No system PATH, registry, firewall, CUDA toolkit or Conda environment is changed.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSCommandPath
$EnvironmentDir = Join-Path $Root ".venv"
$LocalPython = Join-Path $EnvironmentDir "Scripts\python.exe"
$SharedPython = $env:NEURALAB_BASE_PYTHON

function Invoke-NeuraLabPython {
    param([Parameter(Mandatory)][string]$Executable,[Parameter(Mandatory)][string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
}

Push-Location -LiteralPath $Root
try {
    if (-not (Test-Path -LiteralPath $LocalPython -PathType Leaf)) {
        if ($TestOnly) { throw "Project environment missing. Run setup.ps1 first." }
        if (-not $Python) {
            if ($SharedPython -and (Test-Path -LiteralPath $SharedPython -PathType Leaf)) {
                $Python = $SharedPython
            } elseif (Get-Command py.exe -ErrorAction SilentlyContinue) {
                $Python = (& py.exe -3 -c "import sys; print(sys.executable)").Trim()
            } elseif (Get-Command python.exe -ErrorAction SilentlyContinue) {
                $Python = (& python.exe -c "import sys; print(sys.executable)").Trim()
            } else {
                throw "Use .\setup.ps1 -Python 'C:\Path\To\python.exe' (Python 3.11+)."
            }
        }
        $Python = (Resolve-Path -LiteralPath $Python).Path
        Invoke-NeuraLabPython $Python @("-c","import sys; assert sys.version_info >= (3,11), 'Requires Python 3.11+'")
        $VenvArgs = @("-m","venv")
        if (-not $Isolated -and $Python -eq $SharedPython -and -not $TorchIndexUrl) {
            Write-Host "Reusing packages from the configured base interpreter."
            $VenvArgs += "--system-site-packages"
        }
        $VenvArgs += $EnvironmentDir
        Invoke-NeuraLabPython $Python $VenvArgs
    } elseif ($Isolated) {
        $ConfigPath = Join-Path $EnvironmentDir "pyvenv.cfg"
        if (Select-String -LiteralPath $ConfigPath -Pattern 'include-system-site-packages\s*=\s*true' -Quiet) {
            throw "The existing .venv reuses packages. Create an isolated copy of the project in a new directory."
        }
    }

    if (-not $TestOnly) {
        $PipArgs = @("-m","pip","install","--disable-pip-version-check")
        if ($TorchIndexUrl) {
            Invoke-NeuraLabPython $LocalPython ($PipArgs + @("--index-url",$TorchIndexUrl,"torch>=2.7","torchvision>=0.22"))
        }
        $Deps = @("numpy>=2.1","torch>=2.7","torchvision>=0.22","Pillow>=10.4",
                  "PySide6-Essentials>=6.8","safetensors>=0.5","scipy>=1.13")
        if ($Dev) { $Deps += @("pytest>=8","ruff>=0.11") }
        Invoke-NeuraLabPython $LocalPython ($PipArgs + $Deps)
    }
    Invoke-NeuraLabPython $LocalPython @("-m","pip","check")
    Invoke-NeuraLabPython $LocalPython @("-X","utf8","-m","neuralab.doctor")
    if ($Dev) { Invoke-NeuraLabPython $LocalPython @("-X","utf8","-m","pytest","-q") }
    Write-Host "Ready. Double-click Start-NeuraLab.cmd to start."
} finally {
    Pop-Location
}
