$ErrorActionPreference = "Continue"
$dois = @(
  "10.1287/mnsc.40.8.999",
  "10.1287/mnsc.43.1.64",
  "10.1287/mnsc.49.10.1287.17315",
  "10.1287/msom.1070.0183",
  "10.1287/opre.1040.0127",
  "10.1016/j.sorms.2015.03.001",
  "10.1038/nature14236"
)
$out = @()
foreach ($d in $dois) {
  $url = "https://api.crossref.org/works/$d"
  try {
    $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 40 -Headers @{"User-Agent"="research-agent/1.0 (mailto:research@example.org)"}
    $m = ($r.Content | ConvertFrom-Json).message
    $rec = [pscustomobject]@{
      doi = $m.DOI
      title = @($m.title)[0]
      year = $m.issued.'date-parts'[0][0]
      journal = @($m.'container-title')[0]
      volume = $m.volume
      issue = $m.issue
      page = $m.page
      authors = (@($m.author | ForEach-Object { "$($_.family) $($_.given)" }) -join "; ")
    }
    $out += $rec
    Write-Output ("{0} | {1} | {2} {3}({4}): {5}" -f $rec.year, $rec.journal, $rec.volume, $rec.issue, $rec.page, $rec.doi)
  } catch {
    Write-Output "FAIL $d -> $($_.Exception.Message)"
  }
  Start-Sleep -Milliseconds 1500
}
$out | ConvertTo-Json -Depth 4 | Out-File -FilePath "perishable_pricing/data/processed/refs_meta.json" -Encoding utf8
