# Dot-source from a checkout located on a data drive before installing or running.
$cache = Join-Path $PSScriptRoot 'runtime'
New-Item -ItemType Directory -Force -Path $cache | Out-Null
foreach ($name in @('TEMP','TMP','TMPDIR','PIP_CACHE_DIR','CONDA_PKGS_DIRS','CONDA_ENVS_PATH',
                     'XDG_CACHE_HOME','NUMBA_CACHE_DIR','HF_HOME','TORCH_HOME','BLENDER_USER_CACHE')) {
    $dir = Join-Path $cache $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    [Environment]::SetEnvironmentVariable($name, $dir, 'Process')
}
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
