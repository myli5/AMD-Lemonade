# Windows 11 build >= 26100 and a Ryzen AI NPU with its driver are required.
(Get-CimInstance Win32_OperatingSystem | Select-Object Caption, BuildNumber | Format-List | Out-String).Trim()
& C:\Windows\System32\AMD\xrt-smi.exe examine | Select-String -Pattern 'Release|NPU Driver|NPU Firmware|NPU Strix|NPU Phoenix|NPU Krackan|BDF'
