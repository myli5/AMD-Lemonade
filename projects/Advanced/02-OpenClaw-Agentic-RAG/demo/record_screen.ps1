# Optional: record a LIVE screen capture of the demo with ffmpeg (Windows desktop capture).
# Start this, run the commands from README "Live demo script" in another terminal, press q here to stop.
param([string]$Out = "$PSScriptRoot\live_demo.mp4", [int]$Fps = 30)
Write-Host "Recording the primary screen to $Out - press q to stop."
ffmpeg -y -f gdigrab -framerate $Fps -i desktop -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p $Out
