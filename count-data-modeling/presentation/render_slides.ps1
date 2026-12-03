# Renders every slide to PNG with the installed PowerPoint, for visual QA. Output: presentation/render/
param([string]$Deck = "$PSScriptRoot\Hospitality_Count_Forecasting_E2E_Presentation.pptx",
      [string]$Out = "$PSScriptRoot\render")
New-Item -ItemType Directory -Force $Out | Out-Null
Get-ChildItem $Out -Filter *.PNG -ErrorAction SilentlyContinue | Remove-Item -Force
$app = New-Object -ComObject PowerPoint.Application
$wasOpen = $app.Presentations.Count
try {
  $pres = $app.Presentations.Open($Deck, $true, $false, $false)
  $pres.Export($Out, "PNG", 1600, 900)
  $pres.Close()
} finally { if ($wasOpen -eq 0) { $app.Quit() } }
(Get-ChildItem $Out -Filter *.PNG).Count
