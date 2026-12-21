@echo off
setlocal
set "BALATRO_PROBE=%~dp0"
powershell.exe -NoLogo -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $os=Get-CimInstance Win32_OperatingSystem; $cpu=Get-CimInstance Win32_Processor | Select-Object -First 1; $gpu=@(Get-CimInstance Win32_VideoController | ForEach-Object { [ordered]@{name=$_.Name;driver=$_.DriverVersion} }); $nv=Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue; $cuda=@(); if($nv){ $cuda=@(& $nv.Source '--query-gpu=name,memory.total,memory.free,driver_version,compute_cap' '--format=csv,noheader,nounits' 2>$null); if($LASTEXITCODE -ne 0){$cuda=@(& $nv.Source '--query-gpu=name,memory.total,memory.free,driver_version' '--format=csv,noheader,nounits' 2>$null); if($LASTEXITCODE -ne 0){$cuda=@()}} }; $disk=Get-CimInstance Win32_LogicalDisk -Filter ('DeviceID=' + [char]39 + $env:SystemDrive + [char]39); $data=[ordered]@{schema='balatro-hardware-v1';os=$os.Caption;architecture=$os.OSArchitecture;cpu=$cpu.Name;threads=$cpu.NumberOfLogicalProcessors;ram_gib=[math]::Round($os.TotalVisibleMemorySize/1MB,1);available_gib=[math]::Round($os.FreePhysicalMemory/1MB,1);system_disk_free_gib=[math]::Round($disk.FreeSpace/1GB,1);gpu=$gpu;nvidia_name_totalMiB_freeMiB_driver_optionalCC=$cuda;python_launcher=[bool](Get-Command py.exe -ErrorAction SilentlyContinue);uv=[bool](Get-Command uv.exe -ErrorAction SilentlyContinue)}; $json=$data | ConvertTo-Json -Depth 5; Write-Host $json; $dest=Join-Path $env:BALATRO_PROBE 'balatro-hardware.json'; [IO.File]::WriteAllText($dest,$json,[Text.UTF8Encoding]::new($false)); Write-Host 'Saved balatro-hardware.json next to this file.'"
if errorlevel 1 (
  echo Check failed. Extract the ZIP to a writable folder and retry.
  if not "%~1"=="--quiet" pause
  exit /b 1
)
if not "%~1"=="--quiet" pause
exit /b 0
