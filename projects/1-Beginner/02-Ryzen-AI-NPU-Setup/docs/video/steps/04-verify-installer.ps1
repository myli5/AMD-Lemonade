# Download (public, ~6.6 GB):
#   Invoke-WebRequest https://download.amd.com/opendownload/RyzenAI/1.9.0/ryzen-ai-1.9.0-msi.zip -OutFile $d\ryzen-ai-1.9.0-msi.zip
$d = "$env:USERPROFILE\Downloads\ryzenai-1.9.0"
Expand-Archive "$d\ryzen-ai-1.9.0-msi.zip" "$d\extracted" -Force
Get-ChildItem "$d\extracted" -Filter *.msi | Select-Object Name, Length | Format-Table | Out-String
'{0} cab files' -f (Get-ChildItem "$d\extracted" -Filter *.cab).Count
$s = Get-AuthenticodeSignature "$d\extracted\ryzen-ai-1.9.0.msi"
'Signature: {0}   Signer: {1}' -f $s.Status, ($s.SignerCertificate.Subject -split ',')[0]
