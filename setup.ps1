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

function Get-NeuraLabInterpreter {
    if ($SharedPython -and (Test-Path -LiteralPath $SharedPython -PathType Leaf)) {
        return $SharedPython
    }
    $Probe = "import sys; assert sys.version_info >= (3,11); print(sys.executable)"
    foreach ($Name in @("py.exe", "python.exe")) {
        $App = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $App) { continue }
        if ($Name -eq "python.exe" -and $App.Source -like "*\WindowsApps\python.exe") { continue }
        $ProbeArgs = @("-c", $Probe)
        if ($Name -eq "py.exe") { $ProbeArgs = @("-3") + $ProbeArgs }
        $Path = & $App.Source @ProbeArgs
        if ($LASTEXITCODE -eq 0 -and $Path) { return $Path.Trim() }
    }
    throw "Use .\setup.ps1 -Python 'C:\Path\To\python.exe' (Python 3.11+)."
}

Push-Location -LiteralPath $Root
try {
    if (-not (Test-Path -LiteralPath $LocalPython -PathType Leaf)) {
        if ($TestOnly) { throw "Project environment missing. Run setup.ps1 first." }
        if (-not $Python) { $Python = Get-NeuraLabInterpreter }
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
        $ReadDeps = "import tomllib; p=tomllib.load(open('pyproject.toml','rb'))['project']; print(*p['dependencies'],sep=chr(10))"
        if ($Dev) { $ReadDeps += "; print(*p['optional-dependencies']['dev'],sep=chr(10))" }
        $Deps = @(Invoke-NeuraLabPython $LocalPython @("-c",$ReadDeps))
        if (-not $Deps.Count) { throw "No dependencies found in pyproject.toml" }
        Invoke-NeuraLabPython $LocalPython ($PipArgs + $Deps)
    }
    Invoke-NeuraLabPython $LocalPython @("-m","pip","check")
    Invoke-NeuraLabPython $LocalPython @("-X","utf8","-m","neuralab.doctor")
    if ($Dev) { Invoke-NeuraLabPython $LocalPython @("-X","utf8","-m","pytest","-q") }
    Write-Host "Ready. Double-click Start-NeuraLab.cmd to start."
} finally {
    Pop-Location
}
