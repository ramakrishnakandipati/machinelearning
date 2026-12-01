# Renders every slide to PNG using the installed PowerPoint (for visual QA). Output: presentation/render/
param([string]$Deck = "$PSScriptRoot\Hospitality_Feature_Selection_E2E_Presentation.pptx",
      [string]$Out = "$PSScriptRoot\render")
New-Item -ItemType Directory -Force $Out | Out-Null
Get-ChildItem $Out -Filter *.png -ErrorAction SilentlyContinue | Remove-Item -Force
$app = New-Object -ComObject PowerPoint.Application
try {
  $pres = $app.Presentations.Open($Deck, $true, $false, $false)
  $pres.Export($Out, "PNG", 1600, 900)
  $pres.Close()
} finally { $app.Quit() }
(Get-ChildItem $Out -Filter *.png).Count
