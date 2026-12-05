$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
$taskScript = Join-Path $taskRoot 'scripts\serve_search.py'
try {
    $taskStatus = Invoke-RestMethod 'http://127.0.0.1:18632/api/status' -TimeoutSec 2
    if ($taskStatus.model -ne 'BAAI/bge-small-zh-v1.5') { throw '端口已由其他服务使用' }
    Write-Output '搜索已运行：http://127.0.0.1:18632'
    exit 0
} catch {
    if (Get-NetTCPConnection -LocalPort 18632 -State Listen -ErrorAction SilentlyContinue) { throw '端口18632已被占用，请检查现有服务。' }
}
Start-Process -FilePath $taskPython -ArgumentList @('-X', 'utf8', ('"' + $taskScript + '"'), '--port', '18632') -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $taskRoot 'search.stdout.log') -RedirectStandardError (Join-Path $taskRoot 'search.stderr.log')
Write-Output '正在启动。就绪后打开：http://127.0.0.1:18632'
